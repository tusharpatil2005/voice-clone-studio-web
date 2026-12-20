# Voice Clone Studio Web

The browser edition generates reference-voice speech with the public [Chatterbox Multilingual Space](https://huggingface.co/spaces/ResembleAI/Chatterbox-Multilingual-TTS). Text and reference recordings are sent to that service. Its availability, queue, and free usage limits apply.

Hinglish spelling conversion runs in the browser with [AksharaLP](https://huggingface.co/sourojitdotcom/AksharaLP-1M-v2), distributed under the Apache 2.0 license. Pitch and speed run in the browser with [SoundTouchJS](https://github.com/cutterbl/SoundTouchJS/tree/master/packages/core), distributed under the MPL 2.0 license. The browser requests use the [Gradio client](https://github.com/gradio-app/gradio/tree/main/client/js).
