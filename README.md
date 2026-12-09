# Syrax
Machine learning model for automated cervical vertebral maturation (CVM) stage prediction from lateral cephalometric radiographs to support orthodontic diagnosis and treatment planning.

Team members:

•	Turki Saud Alrafie (471103511) 
•	Omar Abdulhadi Alqahtani (462104411)
•	Faisal Mosa Aljuteley (481101901)
•	Abdulrahman Belal (471104501)
•	Ayham Mohammed (452103451)

Problem statement:

Orthodontists and dental students often rely on manual assessment of cervical vertebral maturation (CVM) from lateral cephalometric radiographs to estimate a patient's skeletal growth stage. This process requires experience and careful evaluation of vertebral morphology, making it susceptible to human error, inconsistency, and variability between observers. Incorrect assessment may affect treatment planning and the timing of orthodontic interventions.

Solution summary:

Our AI-based cervical vertebral maturation (CVM) assessment model automatically analyzes lateral cephalometric radiographs and identifies the developmental stage of the cervical vertebrae. The model is designed to assist orthodontists and dental students by providing a fast, consistent, and objective evaluation of skeletal maturity.
By utilizing computer vision and machine learning techniques, the model reduces the risk of human error and inter-observer variability that may occur during manual assessment. The generated prediction can support clinical decision-making, improve treatment planning, and help determine the optimal timing for orthodontic interventions.

Tools and AI models used:

Our system was built in Python using PyTorch and Google Colab for model training and evaluation, and deployed as a web application with FastAPI. The AI pipeline follows a two-stage architecture: in Stage 1, an Ultralytics YOLOv11 object detection model—trained on C2–C4 bounding boxes prepared using Roboflow solely for the cropping step—automatically isolates the cervical vertebrae from full lateral cephalometric X-rays. In Stage 2, a calibrated, equal-weighted dual-CNN ensemble combining DenseNet-121 (for fine bone edges and concavities) and ConvNeXt-Tiny (for overall vertebral morphology) classifies the cropped region into its exact 6-stage CVM class (CS1–CS6) and 3-phase clinical growth group.

Data source (no real patient data):

The dataset consists of lateral cephalometric radiographs obtained from publicly available research and educational sources, primarily the Aariz Cephalometric Dataset (1,000 annotated radiographs). All data used in this project is de-identified, with no patient-identifiable information included.
https://figshare.com/articles/dataset/Aariz_Cephalometric_Dataset/27986417


How to run the code:

1.	Open the project website.
2.	Upload a lateral cephalometric radiograph.
3.	The system automatically detects the cervical vertebrae region using the localization model.
4.	The classification model predicts the patient's CVM stage.
5.	The predicted maturation stage is displayed to support orthodontic assessment and treatment planning.


