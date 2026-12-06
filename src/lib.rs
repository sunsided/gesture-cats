//! Webcam gesture recognition that maps hand and face gestures to cat memes.
//!
//! The browser runs MediaPipe to turn camera frames into landmarks; this crate turns
//! landmarks into a debounced [`Gesture`] so the meme does not flicker between frames.
//!
//! ```mermaid
//! flowchart LR
//!     cam[Webcam frame] --> mp[MediaPipe hand + face landmarker]
//!     mp --> cls[gesture::classify]
//!     cls --> deb[Recognizer debounce]
//!     deb --> meme[Cat meme in the page]
//! ```

pub mod gesture;

use wasm_bindgen::prelude::wasm_bindgen;

pub use gesture::{Face, Gesture, classify};

/// Debounces per-frame classifications into a stable gesture.
///
/// A new gesture becomes current only after it was classified in `hold_frames`
/// consecutive frames.
#[wasm_bindgen]
#[derive(Debug)]
pub struct Recognizer {
    /// Frames a candidate must persist before it replaces [`Recognizer::current`].
    hold_frames: u32,
    /// The gesture last reported as stable.
    current: Gesture,
    /// The gesture seen in the most recent frames, possibly different from `current`.
    candidate: Gesture,
    /// Consecutive frames `candidate` has been seen.
    streak: u32,
}

#[wasm_bindgen]
impl Recognizer {
    /// Creates a recognizer that starts at [`Gesture::Neutral`].
    ///
    /// `hold_frames` of `0` or `1` switches on the first frame.
    #[wasm_bindgen(constructor)]
    #[must_use]
    pub fn new(hold_frames: u32) -> Self {
        Self {
            hold_frames,
            current: Gesture::Neutral,
            candidate: Gesture::Neutral,
            streak: 0,
        }
    }

    /// Feeds one frame and returns the name of the stable gesture.
    ///
    /// `hands` holds the flat `[x, y, z]` world landmarks of up to two hands, and
    /// `right_hands[i]` is non-zero when hand `i` is the user's right hand. `has_face`
    /// is `false` when no face was detected; the blendshape scores are ignored then.
    pub fn update(
        &mut self,
        hands: &[f32],
        right_hands: &[u8],
        has_face: bool,
        jaw_open: f32,
        smile_left: f32,
        smile_right: f32,
    ) -> String {
        let face = has_face.then_some(Face {
            jaw_open,
            smile_left,
            smile_right,
        });

        let right: Vec<bool> = right_hands.iter().map(|&r| r != 0).collect();

        self.push(classify(hands, &right, face)).name().to_owned()
    }
}

/// One-line feature readout of one hand's flat world landmarks, for the debug overlay.
#[wasm_bindgen(js_name = describeHand)]
#[must_use]
pub fn describe_hand(hand: &[f32]) -> String {
    gesture::describe(hand)
}

impl Recognizer {
    /// Feeds one classified frame and returns the stable gesture.
    pub fn push(&mut self, gesture: Gesture) -> Gesture {
        if gesture == self.candidate {
            self.streak = self.streak.saturating_add(1);
        } else {
            self.candidate = gesture;
            self.streak = 1;
        }

        if self.streak >= self.hold_frames {
            self.current = self.candidate;
        }

        self.current
    }

    /// The gesture last reported as stable.
    #[must_use]
    pub fn current(&self) -> Gesture {
        self.current
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switches_only_after_hold_frames() {
        let mut r = Recognizer::new(3);

        assert_eq!(r.push(Gesture::Fist), Gesture::Neutral);
        assert_eq!(r.push(Gesture::Fist), Gesture::Neutral);
        assert_eq!(r.push(Gesture::Fist), Gesture::Fist);
    }

    #[test]
    fn flicker_does_not_switch() {
        let mut r = Recognizer::new(3);
        for g in [
            Gesture::Peace,
            Gesture::Peace,
            Gesture::Point,
            Gesture::Peace,
        ] {
            r.push(g);
        }

        assert_eq!(r.current(), Gesture::Neutral);
    }
}
