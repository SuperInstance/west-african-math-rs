// Compile-verified copy of the CONTRACT.md example.
fn main() {
    use west_african_math::{OwareBoard, YorubaNumeration};
    let digits = YorubaNumeration::to_base20(42);
    assert_eq!(YorubaNumeration::from_base20(&digits), Some(42));
    assert_eq!(OwareBoard::new().total_seeds(), 48);
}
