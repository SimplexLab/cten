//! Rewriting a tensor into an equal one before evaluating it, using the
//! identities between compositions of the paper. The tensor is read as an
//! expression, each identity is a `Rule`, which rewrites the root of an
//! expression when it applies, and `rewrite_with` applies rules all over it
//! until none applies any more.
//!
//! The rules here push a function on values `f` down an expression, towards the
//! values it is stored as: through index maps, and into a sparse tensor by
//! Theorem 1, after which `f` is applied to the stored values only. Further
//! identities, such as Theorems 2 and 3 on products of sparse tensors, would be
//! further rules, along with the nodes they rewrite.

use std::rc::Rc;

use crate::expr::{Expr, Node, ValueMap, neutral};
use crate::function::compose;
use crate::tensor::Tensor;

/// An identity `lhs = rhs` between expressions, used left to right.
pub trait Rule<A> {
    fn name(&self) -> &'static str;

    /// The expression `expr` is equal to by this identity, or `None` when the
    /// root of `expr` is not of the form it rewrites. Only the root is looked
    /// at: `rewrite_with` takes care of the rest of the tree.
    fn apply(&self, expr: &Expr<A>) -> Option<Expr<A>>;
}

/// Theorem 1: `f ∘ Σ ∘ Ū ∘ ψ = Σ ∘ (f ∘ U)‾ ∘ ψ` when `ψ` maps every index to a
/// multiset of at most one element and `f(0) = 0`. The two sides agree on the
/// empty multiset as `f(0) = 0`, and on a multiset `{{x}}` as both give `f(x)`.
/// The same holds for any reduction `Ω` and its neutral element `e`, as Lemma 6
/// shows, once `f(e) = e`: this rule applies to all of them.
///
/// Whether `f(e) = e` is found by evaluating `f` at `e`, once per rewrite, and
/// whether `ψ` maps to at most one element by the bound its codomain gives on
/// the size of its multisets, which is never too low.
/// `ψ` is left as it is, so `f` is then applied only where `U` is read: at the
/// stored values, and not at every index of the tensor.
pub struct ElementWiseIntoSparse;

impl<A: PartialEq + 'static> Rule<A> for ElementWiseIntoSparse {
    fn name(&self) -> &'static str {
        "element-wise into sparse (Theorem 1)"
    }

    fn apply(&self, expr: &Expr<A>) -> Option<Expr<A>> {
        let Node::Map { f, input } = expr.node() else {
            return None;
        };
        let Node::Reduce { omega, u, psi } = input.node() else {
            return None;
        };
        // Checked first, so that `f` is not evaluated in vain.
        if psi.codomain().max_len().is_none_or(|len| len > 1) {
            return None;
        }
        let e = neutral(omega);
        if f.apply(&e) != e {
            return None;
        }
        let u = Expr::new(Node::Map {
            f: Rc::clone(f),
            input: u.clone(),
        });
        Some(Expr::new(Node::Reduce {
            omega: Rc::clone(omega),
            u,
            psi: Rc::clone(psi),
        }))
    }
}

/// `f ∘ (T ∘ ρ) = (f ∘ T) ∘ ρ`, which is associativity of composition: applying
/// `f` after reading `T` through `ρ` is reading `f ∘ T` through `ρ`. It costs the
/// same, but brings `f` next to `T`, where other rules may apply, as Theorem 1
/// does to a sparse tensor that is transposed or otherwise re-indexed.
pub struct ElementWiseThroughReindex;

impl<A: 'static> Rule<A> for ElementWiseThroughReindex {
    fn name(&self) -> &'static str {
        "element-wise through re-indexing"
    }

    fn apply(&self, expr: &Expr<A>) -> Option<Expr<A>> {
        let Node::Map { f, input } = expr.node() else {
            return None;
        };
        let Node::Reindex { input, rho } = input.node() else {
            return None;
        };
        let input = Expr::new(Node::Map {
            f: Rc::clone(f),
            input: input.clone(),
        });
        Some(Expr::new(Node::Reindex {
            input,
            rho: Rc::clone(rho),
        }))
    }
}

/// `g ∘ (f ∘ T) = (g ∘ f) ∘ T`, associativity again. Theorem 1 may apply to
/// `g ∘ f` when it does not to `f` alone: with `f(x) = x + 1` and
/// `g(x) = x - 1`, neither keeps 0 but their composition does.
pub struct FuseElementWise;

impl<A: 'static> Rule<A> for FuseElementWise {
    fn name(&self) -> &'static str {
        "fuse element-wise functions"
    }

    fn apply(&self, expr: &Expr<A>) -> Option<Expr<A>> {
        let Node::Map { f: g, input } = expr.node() else {
            return None;
        };
        let Node::Map { f, input } = input.node() else {
            return None;
        };
        let fused: ValueMap<A> = Rc::new(compose(Rc::clone(g), Rc::clone(f)));
        Some(Expr::new(Node::Map {
            f: fused,
            input: input.clone(),
        }))
    }
}

/// The rules `rewrite` applies, in the order it tries them at each node.
pub fn default_rules<A: PartialEq + 'static>() -> Vec<Box<dyn Rule<A>>> {
    vec![
        Box::new(ElementWiseIntoSparse),
        Box::new(ElementWiseThroughReindex),
        Box::new(FuseElementWise),
    ]
}

/// `tensor` rewritten by the default rules into a tensor equal to it at every
/// index, and cheaper or as cheap to evaluate. It may be any tensor built with
/// the functions of this crate.
pub fn rewrite<A: PartialEq + 'static>(tensor: impl Tensor<A> + 'static) -> Expr<A> {
    rewrite_with(tensor, &default_rules())
}

/// `tensor` read as an expression and rewritten by `rules` until none applies
/// anywhere in it. With no rules, this is the expression as read.
pub fn rewrite_with<A: 'static>(
    tensor: impl Tensor<A> + 'static,
    rules: &[Box<dyn Rule<A>>],
) -> Expr<A> {
    rewrite_expr(&Expr::of(tensor), rules)
}

/// The children of a node are rewritten first, then the first rule that
/// applies to the node rewrites it, and what it gives is rewritten in turn,
/// since it may let rules apply further down. The rules must not undo one
/// another: the ones here each move a function on values further down the tree
/// or merge two of them, so a rewrite ends. A node none of whose children
/// changed is kept as it is, so that it still evaluates as the tensor it was
/// read from.
fn rewrite_expr<A: 'static>(expr: &Expr<A>, rules: &[Box<dyn Rule<A>>]) -> Expr<A> {
    let rebuilt = match expr.node() {
        Node::Tensor(_) => expr.clone(),
        Node::Map { f, input } => {
            let rewritten = rewrite_expr(input, rules);
            if rewritten.ptr_eq(input) {
                expr.clone()
            } else {
                Expr::new(Node::Map {
                    f: Rc::clone(f),
                    input: rewritten,
                })
            }
        }
        Node::Reindex { input, rho } => {
            let rewritten = rewrite_expr(input, rules);
            if rewritten.ptr_eq(input) {
                expr.clone()
            } else {
                Expr::new(Node::Reindex {
                    input: rewritten,
                    rho: Rc::clone(rho),
                })
            }
        }
        Node::Reduce { omega, u, psi } => {
            let rewritten = rewrite_expr(u, rules);
            if rewritten.ptr_eq(u) {
                expr.clone()
            } else {
                Expr::new(Node::Reduce {
                    omega: Rc::clone(omega),
                    u: rewritten,
                    psi: Rc::clone(psi),
                })
            }
        }
    };
    for rule in rules {
        if let Some(rewritten) = rule.apply(&rebuilt) {
            return rewrite_expr(&rewritten, rules);
        }
    }
    rebuilt
}
