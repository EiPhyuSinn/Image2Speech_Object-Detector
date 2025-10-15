# Image2Speech Object Detector

This project detects objects in an image and generates a spoken description of the detected objects. It combines **object detection** with **text-to-speech** using Hugging Face Transformers and provides an interactive interface with **Gradio**.

## Features

- Detects multiple objects in an image using `facebook/detr-resnet-101`.
- Generates a natural language description of the objects.
- Converts the description to speech using `kakao-enterprise/vits-ljs`.
- Interactive web interface with Gradio to upload images and hear the audio description.

<img width="1867" height="749" alt="image" src="https://github.com/user-attachments/assets/ed860f84-69ef-47b4-99a9-3efadbfba7f7" />
