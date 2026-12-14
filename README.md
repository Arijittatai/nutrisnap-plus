# NutriSnap+

AI-powered Indian food recognition and calorie estimation.
Upload a food photo, get the dish name, bounding box and nutrition info.

**Live demo:** https://nutrisnap-plus.onrender.com
(free hosting, first load may take ~1 minute)

![NutriSnap+ demo](screenshots/demo.png)

## Tech
- YOLO object detection (98 food classes)
- Flask + Gunicorn backend
- Docker, deployed on Render
- Nutrition lookup table (calories, protein, carbs, fat)

## Run locally
cd backend
pip install -r requirements.txt
python app.py
## Team
This is a B.Tech (CSBS) major project at Sister Nivedita University, Kolkata,
under the supervision of Dr. Soma Dutta.

- Ashis Kumar Prasad
- Arya Dutta
- Arijit Gantait
- Nahaz Hassan Gazi