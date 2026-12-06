# Gesture Cats

Webcam gesture recognition in the browser that maps your hand and face gestures to cat memes.

MediaPipe (hand + face landmarker) turns each camera frame into landmarks; a Rust crate
compiled to WebAssembly classifies them into a gesture and debounces it, and the page shows
the matching cat from [cataas.com](https://cataas.com). The camera never leaves the browser.

| Gesture | Cat |
|---|---|
| ✋ open palm | hiii |
| ✊ fist | fight me |
| 👍 thumbs up | purrfect |
| ✌️ peace | peace out |
| ☝️ point | hmm, actually |
| 😮 open mouth | WHAT |
| 😴 both eyes closed | do not disturb |

## Run locally

```sh
cargo test
wasm-pack build --target web --release --no-typescript
python3 -m http.server   # then open http://localhost:8000
```

Pushes to `main` deploy to GitHub Pages via `.github/workflows/pages.yml`.
