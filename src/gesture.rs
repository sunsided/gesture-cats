//! Gesture classification from MediaPipe hand world landmarks and face blendshapes.
//!
//! Finger state is decided from distances in metric world coordinates, so the result
//! does not depend on the camera aspect ratio, on hand rotation within the image plane,
//! or on which hand is used (a mirrored preview flips handedness).

/// Number of landmarks MediaPipe reports per hand.
pub const HAND_LANDMARKS: usize = 21;

/// Number of `f32` values one hand occupies in the flat landmark slice.
const HAND_FLOATS: usize = 3 * HAND_LANDMARKS;

/// Blendshape score above which a face expression counts as present (range `0.0..=1.0`).
const BLENDSHAPE_THRESHOLD: f32 = 0.5;

/// Cosine of the thumb-to-index angle below which the two form an L (angle above ~37 degrees).
///
/// Measured on a real L: world landmarks put the angle at cos 0.52 to 0.65, not near 0.
const L_SHAPE_MAX_COS: f32 = 0.8;

/// Value of [`Fingers::thumb_spread`] above which the thumb counts as extended.
const THUMB_EXTENDED_RATIO: f32 = 0.65;

/// A recognised gesture. Each variant maps to one cat meme in the front end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gesture {
    /// Nothing recognised: no hand pose and a neutral face.
    Neutral,
    /// All four fingers extended and pointing up, like a wave.
    OpenPalm,
    /// All four fingers extended and pointing sideways, like offering a handshake.
    SidewaysPalm,
    /// All fingers curled, thumb tucked or not pointing up.
    Fist,
    /// Fingers curled, thumb extended and pointing up.
    ThumbsUp,
    /// Index and middle finger extended, ring and pinky curled.
    Peace,
    /// Only the index finger extended.
    Point,
    /// Index finger and thumb spread apart into an L with the left hand: L for loser.
    Loser,
    /// The same L made with the right hand: L for love.
    Love,
    /// Mouth wide open (blendshape `jawOpen`).
    Shocked,
    /// Broad smile (blendshapes `mouthSmileLeft` and `mouthSmileRight`).
    Smile,
    /// Two open palms raised together.
    Praise,
    /// Two fists, ready to box.
    Brawl,
}

impl Gesture {
    /// Stable lowercase identifier shared with the JavaScript meme table.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Neutral => "neutral",
            Self::OpenPalm => "open_palm",
            Self::SidewaysPalm => "sideways_palm",
            Self::Fist => "fist",
            Self::ThumbsUp => "thumbs_up",
            Self::Peace => "peace",
            Self::Point => "point",
            Self::Loser => "loser",
            Self::Love => "love",
            Self::Shocked => "shocked",
            Self::Smile => "smile",
            Self::Praise => "praise",
            Self::Brawl => "brawl",
        }
    }
}

/// Face blendshape scores the classifier uses, each in `0.0..=1.0`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Face {
    /// How far the jaw is open.
    pub jaw_open: f32,
    /// Smile score of the left mouth corner.
    pub smile_left: f32,
    /// Smile score of the right mouth corner.
    pub smile_right: f32,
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
    /// Vector from `self` to `to`.
    fn to(self, to: Self) -> Self {
        Self {
            x: to.x - self.x,
            y: to.y - self.y,
            z: to.z - self.z,
        }
    }

    /// Cosine of the angle between `self` and `other`, both read as vectors.
    fn cos(self, other: Self) -> f32 {
        let origin = Self {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        };
        let dot = self.x * other.x + self.y * other.y + self.z * other.z;

        dot / (self.dist(origin) * other.dist(origin)).max(f32::EPSILON)
    }

    /// Euclidean distance to `other`.
    fn dist(self, other: Self) -> f32 {
        ((self.x - other.x).powi(2) + (self.y - other.y).powi(2) + (self.z - other.z).powi(2))
            .sqrt()
    }
}

/// Per-frame hand features the classifier matches on.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Fingers {
    /// Thumb tip to middle-finger MCP distance relative to palm length; large when spread.
    thumb_spread: f32,
    /// Cosine of the angle between thumb (MCP to tip) and index finger (MCP to tip).
    thumb_index_cos: f32,
    /// Thumb tip above the thumb base (only meaningful when the thumb is extended).
    thumb_up: bool,
    /// Index, middle, ring and pinky extended, in that order.
    long: [bool; 4],
    /// The hand points more horizontally than vertically (wrist to middle-finger knuckle).
    sideways: bool,
}

impl Fingers {
    /// Thumb extended away from the palm.
    fn thumb_extended(&self) -> bool {
        self.thumb_spread > THUMB_EXTENDED_RATIO
    }

    /// Thumb extended and pointing clearly away from the index finger, as in an L.
    fn l_shape(&self) -> bool {
        self.thumb_extended() && self.thumb_index_cos < L_SHAPE_MAX_COS
    }
}

/// One-line feature readout of a hand for the page's debug overlay.
///
/// `hand` is one hand's flat `[x, y, z]` world landmarks; anything else yields `"no hand"`.
#[must_use]
pub fn describe(hand: &[f32]) -> String {
    let Some(points) = parse_hand(hand) else {
        return "no hand".to_owned();
    };
    let f = fingers(&points);
    let long: String = f.long.iter().map(|&e| if e { '1' } else { '0' }).collect();

    format!(
        "fingers={long} thumb_spread={:.2} thumb_index_cos={:.2} thumb_up={} sideways={}",
        f.thumb_spread, f.thumb_index_cos, f.thumb_up, f.sideways
    )
}

/// Classifies one frame.
///
/// `hands` holds the flat `[x, y, z]` world landmarks of zero, one or two hands
/// (`3 * 21` values each); a trailing partial hand is ignored. `right[i]` tells whether
/// hand `i` is the user's right hand; missing entries count as left. Two-hand gestures
/// take priority over one-hand poses, which take priority over face expressions.
#[must_use]
pub fn classify(hands: &[f32], right: &[bool], face: Option<Face>) -> Gesture {
    let (whole_hands, _) = hands.as_chunks::<HAND_FLOATS>();
    let poses: Vec<Option<Gesture>> = whole_hands
        .iter()
        .enumerate()
        .map(|(i, h)| hand_gesture(h.as_slice(), right.get(i).copied().unwrap_or(false)))
        .collect();

    two_hand_gesture(&poses)
        .or_else(|| poses.iter().flatten().next().copied())
        .or_else(|| face.and_then(face_gesture))
        .unwrap_or(Gesture::Neutral)
}

/// Combines two hands showing the same pose into a two-hand gesture.
fn two_hand_gesture(poses: &[Option<Gesture>]) -> Option<Gesture> {
    match poses {
        [Some(Gesture::OpenPalm), Some(Gesture::OpenPalm)] => Some(Gesture::Praise),
        [Some(Gesture::Fist), Some(Gesture::Fist)] => Some(Gesture::Brawl),
        _ => None,
    }
}

/// Classifies the hand pose, or `None` if no hand is given or the pose is unknown.
///
/// Only the L depends on `is_right`; every other pose reads the same with either hand.
fn hand_gesture(hand: &[f32], is_right: bool) -> Option<Gesture> {
    let points = parse_hand(hand)?;
    let fingers = fingers(&points);

    match fingers.long {
        [true, true, true, true] if fingers.sideways => Some(Gesture::SidewaysPalm),
        [true, true, true, true] => Some(Gesture::OpenPalm),
        [true, true, false, false] => Some(Gesture::Peace),
        [true, false, false, false] if fingers.l_shape() && is_right => Some(Gesture::Love),
        [true, false, false, false] if fingers.l_shape() => Some(Gesture::Loser),
        [true, false, false, false] => Some(Gesture::Point),
        [false, false, false, false] if fingers.thumb_extended() && fingers.thumb_up => {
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

    let smiling = face.smile_left > BLENDSHAPE_THRESHOLD && face.smile_right > BLENDSHAPE_THRESHOLD;

    smiling.then_some(Gesture::Smile)
}

/// Turns the flat coordinate slice into points, or `None` unless it holds exactly one hand.
fn parse_hand(hand: &[f32]) -> Option<[Point; HAND_LANDMARKS]> {
    if hand.len() != HAND_FLOATS {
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
        thumb_spread: p[4].dist(p[9]) / palm_length.max(f32::EPSILON),
        thumb_index_cos: p[2].to(p[4]).cos(p[5].to(p[8])),
        thumb_up: p[4].y < p[2].y,
        long: [
            extended(8, 6),
            extended(12, 10),
            extended(16, 14),
            extended(20, 18),
        ],
        sideways: (p[9].x - wrist.x).abs() > (p[9].y - wrist.y).abs(),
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

    /// Rotates a flat hand by 90 degrees in the image plane so upright fingers point sideways.
    fn rotate(hand: &[f32]) -> Vec<f32> {
        hand.as_chunks::<3>()
            .0
            .iter()
            .flat_map(|&[x, y, z]| [-y, x, z])
            .collect()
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
                classify(&hand(long, thumb), &[], None),
                expected,
                "{long:?} {thumb:?}"
            );
        }
    }

    /// Moves the thumb of a flat hand straight out sideways, at a right angle to the fingers.
    fn thumb_out(hand: &[f32]) -> Vec<f32> {
        let mut hand = hand.to_vec();
        hand[9..15].copy_from_slice(&[-0.08, -0.04, 0.0, -0.12, -0.04, 0.0]);
        hand
    }

    #[test]
    fn l_for_loser() {
        let point = hand([true, false, false, false], None);
        let point_thumb_up = hand([true, false, false, false], Some(true));

        assert_eq!(classify(&thumb_out(&point), &[], None), Gesture::Loser);
        assert_eq!(classify(&thumb_out(&point), &[true], None), Gesture::Love);
        assert_eq!(classify(&point_thumb_up, &[], None), Gesture::Point);
        assert_eq!(classify(&point, &[], None), Gesture::Point);
    }

    #[test]
    fn sideways_open_palm() {
        let palm = hand([true; 4], Some(true));
        let fist = hand([false; 4], None);

        assert_eq!(classify(&rotate(&palm), &[], None), Gesture::SidewaysPalm);
        assert_eq!(classify(&rotate(&fist), &[], None), Gesture::Fist);
    }

    #[test]
    fn two_hand_gestures() {
        let palm = hand([true; 4], Some(true));
        let fist = hand([false; 4], None);
        let point = hand([true, false, false, false], None);
        let unknown = hand([false, true, true, true], None);

        assert_eq!(
            classify(&[palm.clone(), palm.clone()].concat(), &[], None),
            Gesture::Praise
        );
        assert_eq!(
            classify(&[fist.clone(), fist.clone()].concat(), &[], None),
            Gesture::Brawl
        );
        assert_eq!(
            classify(&[palm, fist].concat(), &[], None),
            Gesture::OpenPalm
        );
        assert_eq!(
            classify(&[unknown, point].concat(), &[], None),
            Gesture::Point
        );
    }

    #[test]
    fn unknown_hand_pose_falls_back_to_face() {
        let face = Face {
            jaw_open: 0.9,
            ..Face::default()
        };

        assert_eq!(
            classify(&hand([false, true, true, true], None), &[], Some(face)),
            Gesture::Shocked
        );
    }

    #[test]
    fn face_expressions() {
        let shocked = Face {
            jaw_open: 0.8,
            ..Face::default()
        };
        let smile = Face {
            smile_left: 0.7,
            smile_right: 0.6,
            ..Face::default()
        };
        let smirk = Face {
            smile_left: 0.9,
            ..Face::default()
        };

        assert_eq!(classify(&[], &[], Some(shocked)), Gesture::Shocked);
        assert_eq!(classify(&[], &[], Some(smile)), Gesture::Smile);
        assert_eq!(classify(&[], &[], Some(smirk)), Gesture::Neutral);
        assert_eq!(classify(&[], &[], None), Gesture::Neutral);
    }

    #[test]
    fn malformed_hand_is_ignored() {
        assert_eq!(classify(&[0.0; 10], &[], None), Gesture::Neutral);
    }
}
