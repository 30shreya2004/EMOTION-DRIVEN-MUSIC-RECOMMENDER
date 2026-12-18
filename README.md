# Emotion-Driven Music Recommender 🎵

## Project Overview
The Emotion-Driven Music Recommender is a Python-based application that uses webcam input to detect facial expressions and recommend Indian songs based on the estimated emotion.

The project aims to provide a personalized music recommendation experience by connecting facial expressions with music preferences.

## Objectives
- Detect faces using a webcam.
- Estimate emotions based on facial features.
- Recommend songs according to the detected emotion.
- Provide a simple and interactive music recommendation experience.

## Technologies Used
- Python
- OpenCV
- NumPy
- Haar Cascade Classifier

## Features
- Real-time face detection using a webcam.
- Facial-feature-based emotion estimation.
- Emotion-based Indian song recommendations.
- Displays song titles, artists and movie names.
- Simple keyboard controls.

## Emotions Supported
The current detection logic estimates:
- Happy
- Sad
- Fear
- Neutral

The song database also contains categories for angry, disgust and surprise, but these are not currently returned by the emotion detection function.

## Project Structure

```text
EMOTION-DRIVEN-MUSIC-RECOMMENDER/
│
├── DeepFace.py
├── README.md
└── dl project final.pdf
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/30shreya2004/EMOTION-DRIVEN-MUSIC-RECOMMENDER.git
```

### 2. Navigate to the project folder

```bash
cd EMOTION-DRIVEN-MUSIC-RECOMMENDER
```

### 3. Install the required libraries

```bash
pip install opencv-python numpy
```

### 4. Run the application

```bash
python DeepFace.py
```

Make sure your computer has a working webcam.

## How to Use
1. Run the Python application.
2. Allow webcam access if prompted.
3. The application detects faces and estimates the current emotion.
4. Press `s` to display song recommendations.
5. Press `q` to exit the application.

## Future Enhancements
- Improve emotion detection accuracy.
- Add a graphical user interface.
- Include more regional and international songs.
- Integrate music streaming platforms.
- Maintain mood history and recommendation statistics.
## Project Screenshots

## Project Screenshots

### Emotion Detection and Song Recommendations

![Project Output 1](screenshots/Screenshot%20(571).png)

![Project Output 2](screenshots/Screenshot%20(573).png)

## Author
**Shreya C.**

GitHub: [30shreya2004](https://github.com/30shreya2004)

---

*This project was developed as an academic project to explore computer vision and emotion-based music recommendations.*
