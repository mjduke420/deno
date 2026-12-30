//! Colour matrices. Rows are outputs, columns inputs.

pub(crate) type Matrix = [[f32; 3]; 3];

const SRGB_TO_XYZ: Matrix = [
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.119192, 0.9503041],
];
const SRGB_TO_PROPHOTO: Matrix = [
    [0.529317, 0.330092, 0.140588],
    [0.098368, 0.873465, 0.028169],
    [0.016879, 0.117663, 0.865457],
];

pub(crate) fn multiply(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|row| {
        std::array::from_fn(|column| (0..3).map(|i| a[row][i] * b[i][column]).sum())
    })
}

#[inline]
pub(crate) fn apply(matrix: &Matrix, color: [f32; 3]) -> [f32; 3] {
    matrix.map(|row| row[0] * color[0] + row[1] * color[1] + row[2] * color[2])
}

/// None if the matrix has no inverse.
fn invert(m: &Matrix) -> Option<Matrix> {
    let cofactor = |row: usize, column: usize| {
        let (r1, r2) = ((row + 1) % 3, (row + 2) % 3);
        let (c1, c2) = ((column + 1) % 3, (column + 2) % 3);
        m[r1][c1] * m[r2][c2] - m[r1][c2] * m[r2][c1]
    };
    let determinant: f32 = (0..3)
        .map(|column| m[0][column] * cofactor(0, column))
        .sum();
    (determinant.abs() > 1e-9).then(|| {
        std::array::from_fn(|row| std::array::from_fn(|column| cofactor(column, row) / determinant))
    })
}

/// White-balanced camera colour to linear ProPhoto, by way of linear sRGB like LibRaw.
pub(crate) fn camera_to_prophoto(camera_to_srgb: &Matrix) -> Matrix {
    multiply(&SRGB_TO_PROPHOTO, camera_to_srgb)
}

/// From the matrix cameras are published with, XYZ to camera colour. Scaled so that white
/// stays white.
pub(crate) fn camera_to_srgb(xyz_to_camera: &Matrix) -> Option<Matrix> {
    let srgb_to_camera = multiply(xyz_to_camera, &SRGB_TO_XYZ)
        .map(|row| row.map(|value| value / row.iter().sum::<f32>()));
    invert(&srgb_to_camera)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn white_stays_white() {
        let r8 = [
            [0.9539, -0.2795, -0.1224],
            [-0.4175, 1.1998, 0.2458],
            [-0.0465, 0.1755, 0.6048],
        ];
        let matrix = camera_to_prophoto(&camera_to_srgb(&r8).unwrap());
        for value in apply(&matrix, [1.0; 3]) {
            assert!((value - 1.0).abs() < 1e-4, "{value}");
        }
        assert!(camera_to_srgb(&[[1.0, 2.0, 3.0]; 3]).is_none());
    }
}
