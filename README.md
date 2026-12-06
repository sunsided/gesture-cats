# Gesture Cats

Webcam gesture recognition in the browser that maps your hand and face gestures to cat memes.

MediaPipe (hand + face landmarker) turns each camera frame into landmarks; a Rust crate
compiled to WebAssembly classifies them into a gesture and debounces it, and the page shows
the matching cat from [cataas.com](https://cataas.com). The camera never leaves the browser.

Each gesture shows a random cat from its pool, mostly cats doing the same gesture:

| Gesture | Caption |
|---|---|
| ✋ open palm | hiii |
| 🫱 open palm, sideways | hollo |
| 🙌 two open palms | praise be |
| ✊ fist | fight me |
| 🥊 two fists | square up |
| 👍 thumbs up | purrfect |
| ✌️ peace | peace out |
| ☝️ point | hmm, actually |
| 🫵 L with the left hand | loser |
| 🫶 L with the right hand | L is for love |
| 🔫 finger gun aimed at the camera | pew pew |
| 😮 open mouth | WHAT |
| 😁 big smile | heh |

## Run locally

```sh
cargo test
wasm-pack build --target web --release --no-typescript
python3 -m http.server   # then open http://localhost:8000
```

Append `?debug` to the URL to see the classifier's per-hand features live.

Pushes to `main` deploy to GitHub Pages via `.github/workflows/pages.yml`.

## License

[MIT](LICENSE). The images in `memes/` and the cats loaded from cataas.com belong to
their respective owners and are not covered by this license.
