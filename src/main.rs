use std::rc::Rc;

use cten::{
    COO, Function, HRect, Physical, Product, Stride, Sum, Sup, ValueFunction, compose, diagonalize,
    eye, format_boxed, movedim, multiset_lift, negate, ones, rewrite, rewrite_with, square,
    transpose, zeros,
};

fn main() {
    // Mappings
    let stride = Rc::new(Stride::new(HRect::new(vec![3, 2]), vec![1, 3]));
    let repeat = Rc::new(Stride::new(HRect::new(vec![10, 13]), vec![0, 1]));
    let coo = Rc::new(COO::new(
        HRect::new(vec![6, 5]),
        vec![
            vec![0, 0],
            vec![0, 3],
            vec![4, 2],
            vec![5, 4],
            vec![1, 3],
            vec![2, 0],
        ],
    ));
    let coo_vector = Rc::new(COO::new(
        HRect::new(vec![13]),
        vec![vec![0], vec![4], vec![5], vec![1], vec![10], vec![12]],
    ));

    // Tensors
    let physical = Rc::new(Physical::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
    let lifted = Rc::new(multiset_lift(physical.clone()));
    let strided = Rc::new(compose(physical.clone(), stride));
    let sparse_coo_vector = Rc::new(compose(Sum::new(), compose(lifted.clone(), coo_vector)));
    let repeated_sparse = Rc::new(compose(sparse_coo_vector.clone(), repeat));
    let sparse_coo = Rc::new(compose(Sum::new(), compose(lifted.clone(), coo.clone())));
    let prod_coo = Rc::new(compose(
        Product::new(),
        compose(lifted.clone(), coo.clone()),
    ));
    let sup_coo = Rc::new(compose(Sup::new(), compose(lifted, coo)));
    let diag2d = Rc::new(diagonalize(physical.clone(), 2));
    let diag3d = Rc::new(diagonalize(physical.clone(), 3));
    let identity = Rc::new(eye(6));
    let strided_squared = Rc::new(square(strided.clone()));
    let sparse_coo_squared = Rc::new(square(sparse_coo.clone()));

    // Tensors built with the functions only
    let transposed = Rc::new(transpose(strided.clone()));
    let moved = Rc::new(movedim(Rc::new(ones(vec![2, 3, 4])), 0, 2));
    let negated = Rc::new(negate(physical.clone()));
    let zeroed = Rc::new(zeros(vec![2, 3]));
    let transposed_identity = Rc::new(transpose(identity.clone()));

    // Printing
    println!("strided:\n{strided}");
    println!("\nsparse_coo:\n{sparse_coo}");
    println!("\nsparse_coo_vector:\n{sparse_coo_vector}");
    println!("\nrepeated_sparse:\n{repeated_sparse}");
    println!("\nprod_coo:\n{prod_coo}");
    println!("\nsup_coo:\n{sup_coo}");
    println!("\ndiag2d:\n{diag2d}");
    println!("\ndiag3d:\n{diag3d}");
    println!("\nidentity:\n{identity}");
    println!("\nstrided_squared:\n{strided_squared}");
    println!("\nsparse_coo_squared:\n{sparse_coo_squared}");

    let index = [2, 1];
    println!(
        "strided({}, {}) = {}",
        index[0],
        index[1],
        strided.apply(&index)
    );

    println!("\ntransposed:\n{transposed}");
    println!("\nmoved:\n{moved}");
    println!("\nnegated:\n{negated}");
    println!("\nzeroed:\n{zeroed}");
    // Transposing an identity built over no data at all gives it back.
    println!("\ntransposed_identity:\n{transposed_identity}");

    // Rewriting: by Theorem 1, relu is applied to the 6 stored values of the
    // sparse tensor only, and not at its 30 indices.
    let relu = ValueFunction::new(|x: f32| x.max(0.0));
    let relu_sparse = Rc::new(compose(relu, transpose(sparse_coo.clone())));
    let rewritten = rewrite(relu_sparse.clone());
    println!(
        "\nrelu of transposed sparse_coo: {:?}",
        rewrite_with(relu_sparse, &[])
    );
    println!("rewritten: {rewritten:?}\n{}", format_boxed(&rewritten));
}
