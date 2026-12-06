//! Gesture classification from MediaPipe hand world landmarks and face blendshapes.
//!
//! Finger state is decided from distances in metric world coordinates, so the result
//! does not depend on the camera aspect ratio, on hand rotation within the image plane,
//! or on which hand is used (a mirrored preview flips handedness).

/// Number of landmarks MediaPipe reports per hand.
pub const HAND_LANDMARKS: usize = 21;

/// Blendshape score above which a face expression counts as present (range `0.0..=1.0`).
const BLENDSHAPE_THRESHOLD: f32 = 0.5;

/// Thumb tip to middle-finger MCP distance, relative to palm length, above which the thumb is extended.
const THUMB_EXTENDED_RATIO: f32 = 0.65;

/// A recognised gesture. Each variant maps to one cat meme in the front end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gesture {
    /// Nothing recognised: no hand pose and a neutral face.
    Neutral,
    /// All four fingers extended, like a wave.
    OpenPalm,
    /// All fingers curled, thumb tucked or not pointing up.
    Fist,
    /// Fingers curled, thumb extended and pointing up.
    ThumbsUp,
    /// Index and middle finger extended, ring and pinky curled.
    Peace,
    /// Only the index finger extended.
    Point,
    /// Mouth wide open (blendshape `jawOpen`).
    Shocked,
    /// Both eyes closed (blendshapes `eyeBlinkLeft` and `eyeBlinkRight`).
    Sleepy,
}

impl Gesture {
    /// Stable lowercase identifier shared with the JavaScript meme table.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Neutral => "neutral",
            Self::OpenPalm => "open_palm",
            Self::Fist => "fist",
            Self::ThumbsUp => "thumbs_up",
            Self::Peace => "peace",
            Self::Point => "point",
            Self::Shocked => "shocked",
            Self::Sleepy => "sleepy",
        }
    }
}

/// Face blendshape scores the classifier uses, each in `0.0..=1.0`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Face {
    /// How far the jaw is open.
    pub jaw_open: f32,
    /// Blink score of the left eye.
    pub blink_left: f32,
    /// Blink score of the right eye.
    pub blink_right: f32,
}

/// A 3D point in MediaPipe world coordinates (metres, y pointing down).
#[derive(Debug, Clone, Copy, PartialEq)]
struct Point {
    /// Horizontal coordinate.
    x: f32,
    /// Vertical coordinate; smaller is higher in the image.
    y: f32,
    /// Depth coordinate.
    z: f32,
}

impl Point {
    /// Euclidean distance to `other`.
    fn dist(self, other: Self) -> f32 {
        ((self.x - other.x).powi(2) + (self.y - other.y).powi(2) + (self.z - other.z).powi(2))
            .sqrt()
    }
}

/// Which digits of a hand are extended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Fingers {
    /// Thumb extended away from the palm.
    thumb: bool,
    /// Thumb tip above the thumb base (only meaningful when `thumb` is set).
    thumb_up: bool,
    /// Index, middle, ring and pinky extended, in that order.
    long: [bool; 4],
}

/// Classifies one frame.
///
/// `hand` holds the flat `[x, y, z]` world landmarks of one hand (`3 * 21` values) or is
/// empty when no hand is visible. Hand poses take priority over face expressions.
#[must_use]
pub fn classify(hand: &[f32], face: Option<Face>) -> Gesture {
    hand_gesture(hand)
        .or_else(|| face.and_then(face_gesture))
        .unwrap_or(Gesture::Neutral)
}

/// Classifies the hand pose, or `None` if no hand is given or the pose is unknown.
fn hand_gesture(hand: &[f32]) -> Option<Gesture> {
    let points = parse_hand(hand)?;
    let fingers = fingers(&points);

    match fingers.long {
        [true, true, true, true] => Some(Gesture::OpenPalm),
        [true, true, false, false] => Some(Gesture::Peace),
        [true, false, false, false] => Some(Gesture::Point),
        [false, false, false, false] if fingers.thumb && fingers.thumb_up => {
            Some(Gesture::ThumbsUp)
        }
        [false, false, false, false] => Some(Gesture::Fist),
        _ => None,
    }
}

/// Classifies the face expression, or `None` if it is neutral.
fn face_gesture(face: Face) -> Option<Gesture> {
    if face.jaw_open > BLENDSHAPE_THRESHOLD {
        return Some(Gesture::Shocked);
    }

    let eyes_closed =
        face.blink_left > BLENDSHAPE_THRESHOLD && face.blink_right > BLENDSHAPE_THRESHOLD;

    eyes_closed.then_some(Gesture::Sleepy)
}

/// Turns the flat coordinate slice into points, or `None` unless it holds exactly one hand.
fn parse_hand(hand: &[f32]) -> Option<[Point; HAND_LANDMARKS]> {
    if hand.len() != 3 * HAND_LANDMARKS {
        return None;
    }

    let (triples, _) = hand.as_chunks::<3>();
    let mut points = [Point {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    }; HAND_LANDMARKS];
    for (point, &[x, y, z]) in points.iter_mut().zip(triples) {
        *point = Point { x, y, z };
    }

    Some(points)
}

/// Decides which digits are extended.
///
/// A long finger is extended when its tip is farther from the wrist than its PIP joint;
/// a curled finger folds the tip back towards the palm.
fn fingers(p: &[Point; HAND_LANDMARKS]) -> Fingers {
    let wrist = p[0];
    let extended = |tip: usize, pip: usize| p[tip].dist(wrist) > p[pip].dist(wrist);
    let palm_length = wrist.dist(p[9]);

    Fingers {
        thumb: p[4].dist(p[9]) > THUMB_EXTENDED_RATIO * palm_length,
        thumb_up: p[4].y < p[2].y,
        long: [
            extended(8, 6),
            extended(12, 10),
            extended(16, 14),
            extended(20, 18),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a synthetic upright hand: wrist at the origin, fingers pointing up (negative y).
    ///
    /// `long` marks which of index..pinky are extended; curled fingers fold their tips back
    /// down next to the knuckles. `thumb` is `None` for tucked, or `Some(up)` for extended.
    fn hand(long: [bool; 4], thumb: Option<bool>) -> Vec<f32> {
        let mut p = vec![[0.0_f32; 3]; HAND_LANDMARKS];
        add_thumb(&mut p, thumb);

        for (i, &ext) in long.iter().enumerate() {
            add_finger(&mut p, 5 + 4 * i, -0.03 + 0.02 * idx(i), ext);
        }

        p.into_iter().flatten().collect()
    }

    /// Converts a finger index to `f32` for coordinate arithmetic.
    fn idx(i: usize) -> f32 {
        f32::from(u8::try_from(i).expect("finger index fits in u8"))
    }

    /// Writes one long finger (MCP, PIP, DIP, tip) starting at landmark `base`.
    fn add_finger(p: &mut [[f32; 3]], base: usize, x: f32, extended: bool) {
        p[base] = [x, -0.08, 0.0];
        p[base + 1] = [x, -0.11, 0.0];
        if extended {
            p[base + 2] = [x, -0.13, 0.0];
            p[base + 3] = [x, -0.15, 0.0];
        } else {
            p[base + 2] = [x, -0.09, -0.02];
            p[base + 3] = [x, -0.07, -0.02];
        }
    }

    /// Writes the thumb (landmarks 1..=4): tucked across the palm, or extended up or down.
    fn add_thumb(p: &mut [[f32; 3]], thumb: Option<bool>) {
        p[1] = [-0.03, -0.02, 0.0];
        p[2] = [-0.05, -0.04, 0.0];
        match thumb {
            None => {
                p[3] = [-0.03, -0.06, -0.02];
                p[4] = [0.0, -0.07, -0.03];
            }
            Some(true) => {
                p[3] = [-0.06, -0.08, 0.0];
                p[4] = [-0.07, -0.12, 0.0];
            }
            Some(false) => {
                p[3] = [-0.06, 0.0, 0.0];
                p[4] = [-0.07, 0.04, 0.0];
            }
        }
    }

    #[test]
    fn hand_poses() {
        let cases = [
            ([true; 4], Some(true), Gesture::OpenPalm),
            ([true, true, false, false], None, Gesture::Peace),
            ([true, false, false, false], None, Gesture::Point),
            ([false; 4], Some(true), Gesture::ThumbsUp),
            ([false; 4], Some(false), Gesture::Fist),
            ([false; 4], None, Gesture::Fist),
        ];

        for (long, thumb, expected) in cases {
            assert_eq!(
                classify(&hand(long, thumb), None),
                expected,
                "{long:?} {thumb:?}"
            );
        }
    }

    #[test]
    fn unknown_hand_pose_falls_back_to_face() {
        let face = Face {
            jaw_open: 0.9,
            ..Face::default()
        };

        assert_eq!(
            classify(&hand([false, true, true, true], None), Some(face)),
            Gesture::Shocked
        );
    }

    #[test]
    fn face_expressions() {
        let shocked = Face {
            jaw_open: 0.8,
            ..Face::default()
        };
        let sleepy = Face {
            blink_left: 0.7,
            blink_right: 0.6,
            ..Face::default()
        };
        let wink = Face {
            blink_left: 0.9,
            ..Face::default()
        };

        assert_eq!(classify(&[], Some(shocked)), Gesture::Shocked);
        assert_eq!(classify(&[], Some(sleepy)), Gesture::Sleepy);
        assert_eq!(classify(&[], Some(wink)), Gesture::Neutral);
        assert_eq!(classify(&[], None), Gesture::Neutral);
    }

    #[test]
    fn malformed_hand_is_ignored() {
        assert_eq!(classify(&[0.0; 10], None), Gesture::Neutral);
    }
}
