# Voice Clone Studio Web

[Open the live app](https://tusharpatil2005.github.io/voice-clone-studio-web/)

- [ZeroGPU usage limits and reset rules](https://huggingface.co/docs/hub/spaces-zerogpu#usage-tiers)
- [Check your signed-in Hugging Face account's remaining quota and reset time](https://huggingface.co/docs/huggingface_hub/en/guides/manage-spaces#track-your-zerogpu-quota)

The browser edition generates reference-voice speech with the public [Chatterbox Multilingual Space](https://huggingface.co/spaces/ResembleAI/Chatterbox-Multilingual-TTS). Text and reference recordings are sent to that service. Its availability, queue, and free usage limits apply.

Use **Sign in with Hugging Face** in the web app to use your account's ZeroGPU quota. A free account includes 5 minutes of daily GPU time. The app uses Hugging Face’s browser sign-in and keeps its short-lived session in memory until the page closes or you sign out.

Hinglish spelling conversion runs in the browser with [AksharaLP](https://huggingface.co/sourojitdotcom/AksharaLP-1M-v2), distributed under the Apache 2.0 license. Pitch and speed run in the browser with [SoundTouchJS](https://github.com/cutterbl/SoundTouchJS/tree/master/packages/core), distributed under the MPL 2.0 license. The browser requests use the [Gradio client](https://github.com/gradio-app/gradio/tree/main/client/js).
