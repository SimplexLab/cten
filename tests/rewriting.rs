use std::cell::Cell;
use std::rc::Rc;

use cten::{
    COO, ElementWiseIntoSparse, Expr, Function, HRect, Node, Physical, Rule, Stride, Sup, Tensor,
    ValueFunction, Values, compose, diagonalize, eye, multiset_lift, negate, rewrite, rewrite_with,
    sparse_coo_tensor, sparse_latticed_tensor, square, stack, sum, transpose,
};

/// Every index of a hrect of the given shape.
fn indices(shape: &[usize]) -> Vec<Vec<usize>> {
    shape.iter().fold(vec![vec![]], |prefixes, &extent| {
        prefixes
            .iter()
            .flat_map(|prefix| {
                (0..extent).map(move |coord| {
                    let mut index = prefix.clone();
                    index.push(coord);
                    index
                })
            })
            .collect()
    })
}

/// `tensor` read as an expression, with no rule applied.
fn read(tensor: impl Tensor + 'static) -> Expr {
    rewrite_with(tensor, &[])
}

/// The shape of the tree of an expression, such as `Reduce(Map(Tensor))`.
trait Shape {
    fn shape(&self) -> String;
}

impl Shape for Expr {
    fn shape(&self) -> String {
        format!("{self:?}")
    }
}

/// Checks that two tensors have one domain and agree at each of its indices.
fn assert_same(actual: &dyn Tensor, expected: &dyn Tensor) {
    let domain = expected.domain();
    assert_eq!(actual.domain(), domain);
    for index in indices(domain.shape()) {
        assert_eq!(actual.apply(&index), expected.apply(&index), "at {index:?}");
    }
}

/// Whether two tensors of one domain differ at some index.
fn differ(a: &dyn Tensor, b: &dyn Tensor) -> bool {
    indices(a.domain().shape())
        .iter()
        .any(|index| a.apply(index) != b.apply(index))
}

/// Stored values, with negative ones so that `relu` and `square` change them.
fn stored() -> Vec<f32> {
    vec![1.5, -2.0, 3.0, -0.5, 5.0, -6.0]
}

fn values() -> Physical {
    Physical::new(stored())
}

/// A row-major 2 × 3 matrix over the stored values.
fn matrix() -> impl Tensor + 'static {
    compose(values(), Stride::new(HRect::new(vec![2, 3]), vec![3, 1]))
}

/// The coordinates of the sparse examples, one row per dimension, all distinct.
fn coordinates() -> Vec<Vec<usize>> {
    vec![vec![0, 0, 4, 5, 1, 2], vec![0, 3, 2, 4, 3, 0]]
}

fn sparse() -> impl Tensor + 'static {
    sparse_coo_tensor(coordinates(), values(), vec![6, 5])
}

fn latticed() -> impl Tensor + 'static {
    sparse_latticed_tensor(
        matrix(),
        vec![vec![1, 0], vec![0, 2], vec![1, 1]],
        vec![0, 0, 0],
        vec![2, 5, 4],
    )
}

fn relu() -> ValueFunction<f32> {
    ValueFunction::new(|x: f32| x.max(0.0))
}

/// Functions on values with `f(0) = 0`, for Theorem 1 to apply to.
fn zero_preserving() -> Vec<ValueFunction<f32>> {
    vec![
        ValueFunction::new(|x: f32| -x),
        ValueFunction::new(|x: f32| x * x),
        relu(),
        ValueFunction::new(f32::tanh),
    ]
}

/// Checks, for each zero-preserving `f`, that `f ∘ tensor` rewrites to an
/// expression of shape `expected`, and that the rewrite changes no value.
fn assert_pushed_in<T: Tensor + 'static>(tensor: impl Fn() -> T, expected: &str) {
    for f in zero_preserving() {
        let original = Rc::new(compose(f, tensor()));
        let rewritten = rewrite(Rc::clone(&original));
        assert_eq!(rewritten.shape(), expected);
        assert_same(&rewritten, &*original);
    }
}

// Tensors built with the functions of the crate are read back as the
// compositions they are, and evaluate as they did.
#[test]
fn a_tensor_is_read_as_the_composition_it_was_built_as() {
    assert_eq!(read(values()).shape(), "Tensor");
    assert_eq!(read(matrix()).shape(), "Reindex(Tensor)");
    assert_eq!(read(sparse()).shape(), "Reduce(Tensor)");
    assert_eq!(
        read(compose(relu(), transpose(sparse()))).shape(),
        "Map(Reindex(Reduce(Tensor)))"
    );
    assert_eq!(read(eye(3)).shape(), "Reduce(Reduce(Tensor))");
    assert_same(&read(latticed()), &latticed());
}

// A tensor read but not rewritten evaluates as itself, not as a copy of it.
#[test]
fn an_expression_evaluates_as_the_tensor_it_was_read_from() {
    let sparse: Rc<dyn Tensor> = Rc::new(sparse());
    let expr = read(Rc::clone(&sparse));
    let Node::Reduce { u, .. } = expr.node() else {
        panic!("a sparse tensor is read as a reduction");
    };

    assert_eq!(expr.parts().is_some(), sparse.parts().is_some());
    assert_eq!(u.domain(), HRect::new(vec![6]));
    assert_same(&expr, &*sparse);
}

// Parts shared through an `Rc`, as `main.rs` shares a lifted tensor between
// several, or erased as `Rc<dyn Tensor>`, are looked into all the same.
#[test]
fn shared_and_erased_parts_are_looked_into() {
    let lifted = Rc::new(multiset_lift(Rc::new(values())));
    let coo = Rc::new(COO::new(
        HRect::new(vec![13]),
        vec![vec![0], vec![4], vec![5], vec![1], vec![10], vec![12]],
    ));
    let sparse: Rc<dyn Tensor> = Rc::new(compose(cten::Sum::new(), compose(lifted, coo)));
    let rewritten = rewrite(compose(relu(), Rc::clone(&sparse)));

    assert_eq!(rewritten.shape(), "Reduce(Map(Tensor))");
    assert_same(&rewritten, &compose(relu(), sparse));
}

/// A tensor of this test's own, which says nothing of its parts.
struct Ramp;

impl Function for Ramp {
    type Domain = HRect;
    type Codomain = Values<f32>;

    fn apply(&self, index: &[usize]) -> f32 {
        index[0] as f32 - 2.0
    }

    fn domain(&self) -> HRect {
        HRect::new(vec![4])
    }

    fn codomain(&self) -> Values<f32> {
        Values::new()
    }
}

// What is not known to be a composition is a leaf, which the rules do not look
// into: a tensor of another crate, a jagged tensor, or a function on values
// from another type of values.
#[test]
fn what_is_not_known_to_be_a_composition_is_a_leaf() {
    let parts: Vec<Rc<dyn Tensor>> = vec![Rc::new(values()), Rc::new(values())];
    let from_ints = compose(
        ValueFunction::new(|x: i64| x as f32),
        Physical::new(vec![1_i64, 2, 3]),
    );

    assert_eq!(read(Ramp).shape(), "Tensor");
    assert_eq!(
        rewrite(compose(relu(), diagonalize(Ramp, 2))).shape(),
        "Reduce(Map(Tensor))"
    );
    assert_eq!(read(stack(parts, 0)).shape(), "Tensor");
    assert_eq!(read(from_ints).shape(), "Tensor");
    assert!(matches!(
        read(compose(
            ValueFunction::new(|x: i64| x as f32),
            Physical::new(vec![1_i64])
        ))
        .node(),
        Node::Tensor(_)
    ));
}

#[test]
fn a_zero_preserving_function_moves_into_a_diagonal_tensor() {
    assert_pushed_in(|| diagonalize(values(), 2), "Reduce(Map(Tensor))");
    assert_pushed_in(|| diagonalize(values(), 3), "Reduce(Map(Tensor))");
}

#[test]
fn a_zero_preserving_function_moves_into_a_sparse_coo_tensor() {
    assert_pushed_in(sparse, "Reduce(Map(Tensor))");
}

#[test]
fn a_zero_preserving_function_moves_into_a_sparse_latticed_tensor() {
    assert_pushed_in(latticed, "Reduce(Reindex(Map(Tensor)))");
}

// The helpers of `functions` are read like any composition.
#[test]
fn the_helpers_of_the_crate_are_rewritten_too() {
    let negated = rewrite(negate(sparse()));
    let squared = rewrite(square(transpose(diagonalize(values(), 2))));

    assert_eq!(negated.shape(), "Reduce(Map(Tensor))");
    assert_eq!(squared.shape(), "Reindex(Reduce(Map(Tensor)))");
    assert_same(&negated, &negate(sparse()));
    assert_same(&squared, &square(transpose(diagonalize(values(), 2))));
}

// The diagonal of `eye` is a product over the empty multiset, so `f` moves in
// once more when `f(1) = 1`, by the same rule with the neutral element of a
// product: `relu` is then never evaluated, and `negate` only on the diagonal.
#[test]
fn a_function_moves_into_eye_as_far_as_it_keeps_neutral_elements() {
    let relu_rewritten = rewrite(compose(relu(), eye(4)));
    let negated_rewritten = rewrite(negate(eye(4)));

    assert_eq!(relu_rewritten.shape(), "Reduce(Reduce(Map(Tensor)))");
    assert_eq!(negated_rewritten.shape(), "Reduce(Map(Reduce(Tensor)))");
    assert_same(&relu_rewritten, &compose(relu(), eye(4)));
    assert_same(&negated_rewritten, &negate(eye(4)));
}

// `f ∘ (A ∘ ρ) = (f ∘ A) ∘ ρ` brings `f` next to the sparse tensor first.
#[test]
fn a_zero_preserving_function_moves_through_a_transpose_into_a_sparse_tensor() {
    assert_pushed_in(|| transpose(sparse()), "Reindex(Reduce(Map(Tensor)))");
}

#[test]
fn nested_zero_preserving_functions_both_move_in() {
    let nested = || compose(ValueFunction::new(f32::tanh), square(sparse()));
    let rewritten = rewrite(nested());

    assert_eq!(rewritten.shape(), "Reduce(Map(Tensor))");
    assert_same(&rewritten, &nested());
}

// Neither `x + 1` nor `x - 1` keeps 0, but their composition does: fusing them
// lets Theorem 1 apply to it.
#[test]
fn functions_that_only_keep_zero_together_move_in_together() {
    let nested = || {
        compose(
            ValueFunction::new(|x: f32| x - 1.0),
            compose(ValueFunction::new(|x: f32| x + 1.0), sparse()),
        )
    };
    let rewritten = rewrite(nested());

    assert_eq!(rewritten.shape(), "Reduce(Map(Tensor))");
    assert_same(&rewritten, &nested());
}

// The rule asks `f(e) = e` of the neutral element `e` of the reduction: -∞ for
// a sup, which doubling keeps and `relu` does not.
#[test]
fn a_function_moves_into_a_sup_tensor_when_it_keeps_its_neutral_element() {
    let sup = || {
        let coo = COO::new(HRect::new(vec![6]), vec![vec![0], vec![4], vec![5]]);
        compose(Sup::new(), compose(multiset_lift(values()), coo))
    };
    let doubled = || compose(ValueFunction::new(|x: f32| 2.0 * x), sup());

    assert_eq!(rewrite(doubled()).shape(), "Reduce(Map(Tensor))");
    assert_eq!(
        rewrite(compose(relu(), sup())).shape(),
        "Map(Reduce(Tensor))"
    );
    assert_same(&rewrite(doubled()), &doubled());
    assert_same(&rewrite(compose(relu(), sup())), &compose(relu(), sup()));
}

/// `Σ ∘ (f ∘ U)‾ ∘ ψ` built by hand from `Σ ∘ Ū ∘ ψ`: what Theorem 1 would
/// rewrite `f ∘ Σ ∘ Ū ∘ ψ` to, whether or not it applies.
fn naive(tensor: impl Tensor + 'static, f: ValueFunction<f32>) -> Expr {
    let expr = read(tensor);
    let Node::Reduce { omega, u, psi } = expr.node() else {
        panic!("{expr:?} is not a reduction tensor");
    };
    let u = Expr::new(Node::Map {
        f: Rc::new(f),
        input: u.clone(),
    });
    Expr::new(Node::Reduce {
        omega: Rc::clone(omega),
        u,
        psi: Rc::clone(psi),
    })
}

// Off the stored values, `f ∘ Σ` gives `f(0)` and `Σ ∘ f̄` gives 0.
#[test]
fn a_function_that_does_not_keep_zero_stays_outside() {
    let functions = || {
        [
            ValueFunction::new(|x: f32| x + 1.0),
            ValueFunction::new(f32::cos),
        ]
    };
    for (f, same) in functions().into_iter().zip(functions()) {
        let original = Rc::new(compose(f, sparse()));
        let rewritten = rewrite(Rc::clone(&original));

        assert_eq!(rewritten.shape(), "Map(Reduce(Tensor))");
        assert_same(&rewritten, &*original);
        assert!(differ(&naive(sparse(), same), &*original));
    }
}

// With two values at `[0, 0]`, `f ∘ Σ` squares their sum and `Σ ∘ f̄` sums
// their squares.
#[test]
fn a_function_stays_outside_a_coo_with_a_repeated_coordinate() {
    let repeated = || {
        sparse_coo_tensor(
            vec![vec![0, 0, 4, 5, 1, 0], vec![0, 3, 2, 4, 3, 0]],
            values(),
            vec![6, 5],
        )
    };
    let rewritten = rewrite(square(repeated()));
    let naive = naive(repeated(), ValueFunction::new(|x: f32| x * x));

    assert_eq!(rewritten.shape(), "Map(Reduce(Tensor))");
    assert_same(&rewritten, &square(repeated()));
    assert_eq!(rewritten.apply(&[0, 0]), (1.5f32 - 6.0).powi(2));
    assert_eq!(naive.apply(&[0, 0]), 1.5f32.powi(2) + 36.0);
}

#[test]
fn a_function_stays_outside_a_sum_over_a_dimension() {
    let rewritten = rewrite(square(sum(matrix(), 1)));
    let naive = naive(sum(matrix(), 1), ValueFunction::new(|x: f32| x * x));

    assert_eq!(rewritten.shape(), "Map(Reduce(Reindex(Tensor)))");
    assert_same(&rewritten, &square(sum(matrix(), 1)));
    assert!(differ(&naive, &square(sum(matrix(), 1))));
}

// Two indices of the physical tensor land on each but the first and last ones.
#[test]
fn a_function_stays_outside_a_sparse_latticed_tensor_of_a_non_injective_basis() {
    let summed = || sparse_latticed_tensor(matrix(), vec![vec![1, 1]], vec![0], vec![4]);
    let rewritten = rewrite(square(summed()));
    let naive = naive(summed(), ValueFunction::new(|x: f32| x * x));

    assert_eq!(rewritten.shape(), "Map(Reduce(Reindex(Tensor)))");
    assert_same(&rewritten, &square(summed()));
    assert!(differ(&naive, &square(summed())));
}

// Under a rule set without pushing through index maps, a re-indexed sparse
// tensor is out of reach of Theorem 1.
#[test]
fn only_the_given_rules_apply() {
    let rules: Vec<Box<dyn Rule<f32>>> = vec![Box::new(ElementWiseIntoSparse)];
    let transposed = || compose(relu(), transpose(sparse()));

    assert_eq!(
        rewrite_with(transposed(), &rules).shape(),
        "Map(Reindex(Reduce(Tensor)))"
    );
    assert_eq!(
        rewrite(transposed()).shape(),
        "Reindex(Reduce(Map(Tensor)))"
    );
}

// What no rule changes is kept as it was read, and evaluates as the tensor it
// was read from.
#[test]
fn a_rewrite_that_changes_nothing_keeps_the_expression() {
    let rewritten = rewrite(square(sum(matrix(), 1)));

    assert_eq!(rewritten.shape(), read(square(sum(matrix(), 1))).shape());
    assert_same(&rewritten, &square(sum(matrix(), 1)));
}

/// `relu`, counting its calls in `calls`.
fn counted_relu(calls: &Rc<Cell<usize>>) -> ValueFunction<f32> {
    let calls = Rc::clone(calls);
    ValueFunction::new(move |x: f32| {
        calls.set(calls.get() + 1);
        x.max(0.0)
    })
}

/// The calls `tensor` makes to the function counted in `calls`, when read at
/// every index of its domain.
fn calls_to_read(tensor: &dyn Tensor, calls: &Rc<Cell<usize>>) -> usize {
    calls.set(0);
    for index in indices(tensor.domain().shape()) {
        tensor.apply(&index);
    }
    calls.get()
}

// The original applies `relu` at each of the 30 indices, the rewritten one at
// the 6 stored values only, also through a transpose.
#[test]
fn a_rewritten_sparse_tensor_applies_the_function_at_its_stored_values_only() {
    let calls = Rc::new(Cell::new(0));
    let original = Rc::new(compose(counted_relu(&calls), sparse()));
    let rewritten = rewrite(Rc::clone(&original));

    assert_eq!(calls_to_read(&*original, &calls), 30);
    assert_eq!(calls_to_read(&rewritten, &calls), 6);

    let transposed = Rc::new(compose(counted_relu(&calls), transpose(sparse())));
    let rewritten = rewrite(Rc::clone(&transposed));
    assert_eq!(calls_to_read(&*transposed, &calls), 30);
    assert_eq!(calls_to_read(&rewritten, &calls), 6);
}

// On `eye(n)`, `relu` moves past the product over no values and is never
// applied, where the original applies it n² times.
#[test]
fn a_rewritten_eye_never_applies_relu() {
    let calls = Rc::new(Cell::new(0));
    let original = Rc::new(compose(counted_relu(&calls), eye(5)));
    let rewritten = rewrite(Rc::clone(&original));

    assert_eq!(calls_to_read(&*original, &calls), 25);
    assert_eq!(calls_to_read(&rewritten, &calls), 0);
}

// Theorem 1 asks once whether `f(0) = 0`, by evaluating `f` at 0.
#[test]
fn rewriting_evaluates_the_function_once_at_the_neutral_element() {
    let calls = Rc::new(Cell::new(0));
    rewrite(compose(counted_relu(&calls), sparse()));

    assert_eq!(calls.get(), 1);
}
