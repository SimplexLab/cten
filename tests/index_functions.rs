use std::{assert_eq, collections::HashMap, rc::Rc};

use cten::{
    Affine, COO, Concat, Diagonal, EmptyMapping, HRect, IndexFunction, IndexSet, InvAffine,
    InvProjection, JaggedDomain, Multiset, Permutation, Physical, Projection, Squeeze, Stride,
    Unsqueeze, Where,
};

/// The indices of a multiset in sorted order, to compare multisets whose
/// elements may come out in different orders.
fn sorted(indices: Multiset<Vec<usize>>) -> Vec<Vec<usize>> {
    let mut elements: Vec<Vec<usize>> = indices.into_iter().collect();
    elements.sort();
    elements
}

#[test]
fn a_stride_goes_from_its_hrect_to_the_flat_positions_it_reaches() {
    let stride = Stride::new(HRect::new(vec![3, 2]), vec![1, 3]);

    assert!(stride.signature().domain().contains(&[2, 1]));
    assert!(!stride.signature().domain().contains(&[3, 0]));
    // The largest index is 2 * 1 + 1 * 3 = 5, so six positions are reached.
    assert_eq!(stride.signature().codomain().ndim(), 1);
    assert!(stride.signature().codomain().contains(&[5]));
    assert!(!stride.signature().codomain().contains(&[6]));
    // A broadcasting stride reaches fewer positions than its domain has indices.
    let repeat = Stride::new(HRect::new(vec![4, 6]), vec![0, 1]);
    assert!(repeat.signature().codomain().contains(&[5]));
    assert!(!repeat.signature().codomain().contains(&[6]));
}

#[test]
fn a_coo_goes_from_its_hrect_to_the_positions_it_stores() {
    let coo = COO::new(
        HRect::new(vec![6, 5]),
        vec![vec![0, 0], vec![4, 2], vec![5, 4]],
    );

    assert!(coo.signature().domain().contains(&[5, 4]));
    assert!(!coo.signature().domain().contains(&[6, 0]));
    assert!(coo.signature().codomain().set().contains(&[2]));
    assert!(!coo.signature().codomain().set().contains(&[3]));
}

#[test]
fn a_diagonal_reaches_as_far_as_its_shortest_dimension() {
    let diagonal = Diagonal::new(HRect::new(vec![6, 4, 6]));

    assert_eq!(diagonal.signature().domain().ndim(), 3);
    assert!(diagonal.signature().domain().contains(&[3, 3, 3]));
    assert!(!diagonal.signature().domain().contains(&[3, 5, 3]));
    assert!(diagonal.signature().codomain().set().contains(&[3]));
    assert!(!diagonal.signature().codomain().set().contains(&[4]));
}

#[test]
fn a_projection_removes_dim_from_index() {
    let proj = Projection::new(HRect::new(vec![2, 3, 4]), 1);

    assert_eq!(proj.signature().codomain().ndim(), 2);
    assert!(proj.signature().codomain().contains(&[1, 3]));
    assert!(!proj.signature().codomain().contains(&[1, 4]));
    assert!(proj.signature().domain().contains(&[1, 2, 3]));
    assert_eq!(proj.map(&[1, 2, 3]), vec![1, 3])
}

#[test]
fn an_inv_projection_sends_each_index_to_the_line_along_its_dim() {
    let inv_proj = InvProjection::new(HRect::new(vec![2, 3, 4]), 1);

    assert_eq!(inv_proj.signature().domain().ndim(), 2);
    assert!(inv_proj.signature().domain().contains(&[1, 3]));
    assert!(!inv_proj.signature().domain().contains(&[1, 4]));
    assert!(inv_proj.signature().codomain().set().contains(&[1, 2, 3]));
    assert_eq!(
        sorted(inv_proj.map(&[1, 3])),
        vec![vec![1, 0, 3], vec![1, 1, 3], vec![1, 2, 3]]
    );
}

// The anti-diagonal of a 3 by 3 matrix: a negative step, made up for by the
// offset.
#[test]
fn an_affine_sends_each_index_to_its_lattice_point() {
    let affine = Affine::new(
        HRect::new(vec![3]),
        vec![vec![1], vec![-1]],
        vec![0, 2],
        HRect::new(vec![3, 3]),
    );

    assert!(affine.signature().domain().contains(&[2]));
    assert!(!affine.signature().domain().contains(&[3]));
    assert!(affine.signature().codomain().contains(&[2, 2]));
    assert_eq!(affine.map(&[0]), vec![0, 2]);
    assert_eq!(affine.map(&[1]), vec![1, 1]);
    assert_eq!(affine.map(&[2]), vec![2, 0]);
}

// Without the offset, the same steps would reach -2 along the second dimension.
#[test]
#[should_panic(expected = "the lattice reaches -2 to 0 along dimension 1")]
fn an_affine_rejects_a_lattice_leaving_its_codomain() {
    Affine::new(
        HRect::new(vec![3]),
        vec![vec![1], vec![-1]],
        vec![0, 0],
        HRect::new(vec![3, 3]),
    );
}

#[test]
#[should_panic(expected = "a basis column per dimension of the domain")]
fn an_affine_rejects_a_basis_of_the_wrong_shape() {
    Affine::new(
        HRect::new(vec![3]),
        vec![vec![1, 0]],
        vec![0],
        HRect::new(vec![3]),
    );
}

// The flattened diagonal of a 3 by 3 matrix: every fourth position is on the
// lattice.
#[test]
fn an_inv_affine_sends_each_index_to_the_lattice_points_on_it() {
    let inv_affine = InvAffine::new(Affine::new(
        HRect::new(vec![3]),
        vec![vec![4]],
        vec![0],
        HRect::new(vec![9]),
    ));

    assert!(inv_affine.signature().domain().contains(&[8]));
    assert!(!inv_affine.signature().domain().contains(&[9]));
    assert!(inv_affine.signature().codomain().set().contains(&[2]));
    assert_eq!(sorted(inv_affine.map(&[4])), vec![vec![1]]);
    assert!(inv_affine.map(&[5]).is_empty());
}

// Dropping the middle axis is affine too, and sends several indices onto each
// one, which the inverse finds all of.
#[test]
fn an_inv_affine_of_a_projection_matches_the_inv_projection() {
    let inv_affine = InvAffine::new(Affine::new(
        HRect::new(vec![2, 3, 4]),
        vec![vec![1, 0, 0], vec![0, 0, 1]],
        vec![0, 0],
        HRect::new(vec![2, 4]),
    ));
    let inv_proj = InvProjection::new(HRect::new(vec![2, 3, 4]), 1);

    for m in 0..2 {
        for p in 0..4 {
            assert_eq!(
                sorted(inv_affine.map(&[m, p])),
                sorted(inv_proj.map(&[m, p]))
            );
        }
    }
}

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

/// Checks `InvAffine::map` at every index of `shape` against a scan of every
/// index of `physical`.
fn assert_inv_affine_matches_a_scan(
    basis: Vec<Vec<i64>>,
    offset: Vec<i64>,
    physical: Vec<usize>,
    shape: Vec<usize>,
) {
    // Scanned in row-major order, so each list of indices comes out sorted.
    let mut expected: HashMap<Vec<usize>, Vec<Vec<usize>>> = HashMap::new();
    for x in indices(&physical) {
        let y = basis
            .iter()
            .zip(&offset)
            .map(|(row, &start)| {
                let coord: i64 = row
                    .iter()
                    .zip(&x)
                    .map(|(&step, &coord)| step * coord as i64)
                    .sum();
                (start + coord) as usize
            })
            .collect();
        expected.entry(y).or_default().push(x);
    }
    let inv_affine = InvAffine::new(Affine::new(
        HRect::new(physical),
        basis,
        offset,
        HRect::new(shape.clone()),
    ));
    // The bound on the size of the multisets is never too low.
    let bound = inv_affine
        .signature()
        .codomain()
        .max_len()
        .expect("an inv affine always bounds its multisets");
    for y in indices(&shape) {
        let lands = expected.remove(&y).unwrap_or_default();
        assert!(
            lands.len() <= bound,
            "{} indices land on {y:?}",
            lands.len()
        );
        assert_eq!(sorted(inv_affine.map(&y)), lands, "at {y:?}");
    }
}

// The lattices of all the sparse latticed tensor examples, one that ends before
// its shape does, and two where several indices land on one.
#[test]
fn an_inv_affine_finds_the_indices_a_scan_finds() {
    let lattices = [
        (vec![vec![3]], vec![0], vec![5], vec![18]),
        (vec![vec![2], vec![3]], vec![0, 0], vec![3], vec![5, 7]),
        (vec![vec![1], vec![1]], vec![0, 0], vec![3], vec![3, 3]),
        (vec![vec![1], vec![-1]], vec![0, 2], vec![3], vec![3, 3]),
        (
            vec![vec![2, 1, 0], vec![2, 0, 1]],
            vec![0, 0],
            vec![3, 2, 2],
            vec![6, 6],
        ),
        (vec![vec![4]], vec![0], vec![3], vec![9]),
        (
            vec![vec![1], vec![1], vec![1]],
            vec![0, 0, 0],
            vec![3],
            vec![3, 3, 3],
        ),
        (
            vec![vec![1, 0], vec![1, 1]],
            vec![0, 0],
            vec![4, 3],
            vec![4, 6],
        ),
        (
            vec![vec![1, 0], vec![0, 1]],
            vec![1, 0],
            vec![2, 2],
            vec![3, 4],
        ),
        (
            vec![vec![0, 1, 0, 4], vec![1, 0, 4, 0]],
            vec![0, 0],
            vec![2, 2, 2, 2],
            vec![6, 6],
        ),
        (
            vec![vec![0, 2, 1], vec![2, 0, 1]],
            vec![0, 0],
            vec![4, 4, 2],
            vec![8, 8],
        ),
        (
            vec![vec![1, 0, 0], vec![0, 3, 1]],
            vec![0, 0],
            vec![4, 2, 3],
            vec![4, 6],
        ),
        (vec![vec![1, 1]], vec![0], vec![3, 3], vec![5]),
        (
            vec![vec![1, 0, 0], vec![0, 0, 1]],
            vec![0, 0],
            vec![2, 3, 4],
            vec![2, 4],
        ),
    ];
    for (basis, offset, physical, shape) in lattices {
        assert_inv_affine_matches_a_scan(basis, offset, physical, shape);
    }
}

// Lattices from a fixed seed: entries from -3 to 3, up to three dimensions to
// land in and four to land from, with the offset and shape chosen to fit.
#[test]
fn an_inv_affine_finds_the_indices_a_scan_finds_on_random_lattices() {
    let mut seed: u64 = 0x2545_F491_4F6C_DD1D;
    let mut next = |bound: u64| {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) % bound
    };
    for _ in 0..1000 {
        let rows = 1 + next(3) as usize;
        let cols = 1 + next(4) as usize;
        let physical: Vec<usize> = (0..cols).map(|_| 1 + next(3) as usize).collect();
        let basis: Vec<Vec<i64>> = (0..rows)
            .map(|_| (0..cols).map(|_| next(7) as i64 - 3).collect())
            .collect();
        let mut offset = Vec::new();
        let mut shape = Vec::new();
        for row in &basis {
            let (low, high) =
                row.iter()
                    .zip(&physical)
                    .fold((0, 0), |(low, high), (&step, &extent)| {
                        let end = step * (extent as i64 - 1);
                        (low + end.min(0), high + end.max(0))
                    });
            offset.push(-low);
            shape.push((high - low + 1) as usize + next(2) as usize);
        }
        assert_inv_affine_matches_a_scan(basis, offset, physical, shape);
    }
}

#[test]
fn a_permutation_reorders_its_domain_and_keeps_its_codomain() {
    let permutation = Permutation::new(HRect::new(vec![2, 3, 4]), vec![2, 0, 1]);

    // Axis 2 of the codomain becomes axis 0 of the domain, and so on, so the
    // domain is the codomain's shape read through `axes`.
    assert_eq!(permutation.axes(), &[2, 0, 1]);
    assert_eq!(permutation.signature().domain().ndim(), 3);
    assert!(permutation.signature().domain().contains(&[3, 1, 2]));
    assert!(!permutation.signature().domain().contains(&[4, 1, 2]));
    assert!(permutation.signature().codomain().contains(&[1, 2, 3]));
    assert!(!permutation.signature().codomain().contains(&[1, 3, 2]));
    assert_eq!(permutation.map(&[3, 1, 2]), vec![1, 2, 3]);
}

#[test]
fn an_empty_mapping_keeps_the_domain_and_codomain_it_was_given() {
    let empty = EmptyMapping::new(HRect::new(vec![6]), HRect::new(vec![0]));

    assert!(empty.signature().domain().contains(&[5]));
    assert!(!empty.signature().domain().contains(&[6]));
    assert!(!empty.signature().codomain().set().contains(&[0]));
    assert!(empty.map(&[5]).is_empty());
}

#[test]
fn an_unsqueeze_adds_an_axis_of_extent_one_to_its_codomain() {
    let unsqueeze = Unsqueeze::new(HRect::new(vec![3, 2]), 1);

    assert!(unsqueeze.signature().domain().contains(&[2, 0, 1]));
    assert!(!unsqueeze.signature().domain().contains(&[2, 1, 1]));
    assert!(unsqueeze.signature().codomain().contains(&[2, 1]));
    assert_eq!(unsqueeze.map(&[2, 0, 1]), vec![2, 1]);
}

#[test]
fn a_squeeze_drops_axes_of_extent_one_from_its_codomain() {
    let squeeze = Squeeze::new(HRect::new(vec![1, 3, 1]), vec![2, 0]);

    assert_eq!(squeeze.signature().domain().ndim(), 1);
    assert!(squeeze.signature().domain().contains(&[2]));
    assert!(!squeeze.signature().domain().contains(&[3]));
    assert!(squeeze.signature().codomain().contains(&[0, 2, 0]));
    // The axes were given out of order; each coordinate still lands back in place.
    assert_eq!(squeeze.map(&[2]), vec![0, 2, 0]);
}

#[test]
#[should_panic(expected = "extent 1")]
fn a_squeeze_rejects_an_axis_that_is_not_of_extent_one() {
    Squeeze::new(HRect::new(vec![2, 3]), vec![0]);
}

#[test]
fn a_concat_goes_from_a_hrect_to_the_jagged_domain_of_its_parts() {
    let concat = Concat::new(
        JaggedDomain::new(vec![HRect::new(vec![2, 3]), HRect::new(vec![2, 1])]),
        1,
    );

    // Extents 3 and 1 along axis 1 add up to 4.
    assert!(concat.signature().domain().contains(&[1, 3]));
    assert!(!concat.signature().domain().contains(&[1, 4]));
    assert!(!concat.signature().domain().contains(&[2, 0]));
    assert_eq!(concat.signature().codomain().ndim(), 3);
    // The part comes first, then the index within it.
    assert_eq!(concat.map(&[1, 2]), vec![0, 1, 2]);
    assert_eq!(concat.map(&[1, 3]), vec![1, 1, 0]);
    assert!(concat.signature().codomain().contains(&[1, 1, 0]));
}

#[test]
#[should_panic(expected = "other extents agree")]
fn a_concat_rejects_parts_whose_other_extents_differ() {
    Concat::new(
        JaggedDomain::new(vec![HRect::new(vec![2, 3]), HRect::new(vec![3, 3])]),
        1,
    );
}

#[test]
fn a_where_sends_each_index_to_the_part_its_condition_picks() {
    let picks = Where::new(
        JaggedDomain::new(vec![HRect::new(vec![3]), HRect::new(vec![3])]),
        Rc::new(Physical::new(vec![true, false, true])),
    );

    assert!(picks.signature().domain().contains(&[2]));
    assert!(!picks.signature().domain().contains(&[3]));
    assert_eq!(picks.map(&[0]), vec![0, 0]);
    assert_eq!(picks.map(&[1]), vec![1, 1]);
    assert_eq!(picks.map(&[2]), vec![0, 2]);
}

/// The bound the codomain of `psi` gives on the size of its multisets.
fn max_len(psi: &impl IndexFunction<Codomain = cten::Multisets<HRect>>) -> Option<usize> {
    psi.signature().codomain().max_len()
}

/// Whether `psi` is known to send every index to at most one index.
fn at_most_one(psi: &impl IndexFunction<Codomain = cten::Multisets<HRect>>) -> bool {
    max_len(psi).is_some_and(|len| len <= 1)
}

#[test]
fn multi_index_functions_bound_the_size_of_their_multisets() {
    let shape = HRect::new(vec![6, 5]);
    let unique = COO::new(shape.clone(), vec![vec![0, 0], vec![4, 2], vec![5, 4]]);
    let repeated = COO::new(shape.clone(), vec![vec![0, 0], vec![4, 2], vec![0, 0]]);
    let rows = InvProjection::new(shape.clone(), 1);
    let empty = EmptyMapping::new(shape.clone(), HRect::new(vec![0]));
    let diagonal = Diagonal::new(HRect::new(vec![4, 4, 4]));

    assert_eq!(max_len(&empty), Some(0));
    assert_eq!(max_len(&diagonal), Some(1));
    assert_eq!(max_len(&unique), Some(1));
    assert_eq!(max_len(&repeated), Some(2));
    assert_eq!(repeated.map(&[0, 0]).len(), 2);
    assert_eq!(max_len(&rows), Some(5));
    assert!(at_most_one(&empty) && at_most_one(&diagonal) && at_most_one(&unique));
    assert!(!at_most_one(&repeated) && !at_most_one(&rows));
}

// A basis of full column rank sends no two indices to one; otherwise only the
// size of the box is claimed, even where, as on a box of one index along the
// kernel, no two indices actually land on one.
#[test]
fn an_inv_affine_is_at_most_one_when_its_basis_is_injective() {
    let inv_affine = |basis: Vec<Vec<i64>>, physical: Vec<usize>, shape: Vec<usize>| {
        let offset = vec![0; shape.len()];
        InvAffine::new(Affine::new(
            HRect::new(physical),
            basis,
            offset,
            HRect::new(shape),
        ))
    };

    assert!(at_most_one(&inv_affine(
        vec![vec![2], vec![3]],
        vec![3],
        vec![5, 7]
    )));
    assert!(at_most_one(&inv_affine(
        vec![vec![1, 0], vec![1, 1]],
        vec![4, 3],
        vec![4, 6]
    )));
    let summed = inv_affine(vec![vec![1, 1]], vec![3, 3], vec![5]);
    assert_eq!(max_len(&summed), Some(9));
    assert!(!at_most_one(&summed));
    assert!(!at_most_one(&inv_affine(
        vec![vec![1, 1]],
        vec![3, 1],
        vec![3]
    )));
}
