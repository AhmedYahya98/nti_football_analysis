from ultralytics import YOLO

model = YOLO("//Users//ahmedyahia//Downloads//nti_fa//models//best.pt")  # load a pretrained YOLOv8n model

results = model.predict(source="//Users//ahmedyahia//Downloads//nti_fa//input_videos//VIDEO-2025-12-14-09-56-23.mp4", save=True)  # predict on an image

print(results[0])

print("********************")
for box in results[0].boxes:
    print(box)  # boxes object for bbox outputs
    