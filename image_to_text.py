# Use a pipeline as a high-level helper
from transformers import pipeline
from PIL import Image, ImageDraw
import gradio as gr
import scipy.io.wavfile as wavfile 


pipe = pipeline("object-detection", model="facebook/detr-resnet-101")
narrator = pipeline("text-to-speech", model="kakao-enterprise/vits-ljs")

def generate_audio(text):
    narrated_text = narrator(text)

    wavfile.write("output.wav", rate=narrated_text["sampling_rate"],
                  data=narrated_text["audio"][0])
    return "output.wav"



def generate_text(objects):
    text = "This image contains"
    labels = {}
    for obj in objects:
        label = obj.get('label')
        if label in labels:
            labels[label] += 1 
        else:
            labels[label] = 1

    labels = list(labels.items()) 
    for i,(label,count) in enumerate(labels):
        if i != len(labels)-1:
            text += str(count) + str(label) 
        else: 
            text += 'and' + str(count) + str(label)

    return text
            

def generate_output(image):
    image = Image.fromarray(image)
    copy = image.copy()
    draw = ImageDraw.Draw(copy)

    objects = pipe(image)

    for obj in objects:
        score = obj.get('score')
        label = obj.get('label')
        box = obj.get('box')
        x1,y1,x2,y2 = box.get('xmin'),box.get('ymin'),box.get('xmax'),box.get('ymax')
        text = f"{obj['label']} {obj['score']:.2f}"
        draw.text((x1, y1 - 15), text, fill="red")
        draw.rectangle((x1,y1,x2,y2), outline="red", width=1)

    generated_text = generate_text(objects)
    audio = generate_audio(generated_text)

    return copy, audio


demo = gr.Interface(
    fn=generate_output,
    inputs= gr.Image(label="Upload an image"),
    outputs=[gr.Image(label="Detected objects"), gr.Audio(label="Generated Audio")],
    title="Object Detector with Detr Resnet",
)

if __name__ == "__main__":
    demo.launch()
