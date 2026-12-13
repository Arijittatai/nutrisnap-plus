from flask import Flask, request, jsonify, render_template
import cv2
import numpy as np
import base64
from PIL import Image
import os
import json
import torch
import torch.nn.functional as F

# ── Patch AAttn for models trained with older ultralytics builds ──────────────
# best.pt stores AAttn with separate 'qk'+'v' but current ultralytics expects 'qkv'.
def _patched_attn_forward(self, x):
    B, C, H, W = x.shape
    N = H * W
    if hasattr(self, 'qkv'):
        qkv = self.qkv(x).flatten(2).transpose(1, 2)
        if self.area > 1:
            qkv = qkv.reshape(B * self.area, N // self.area, C * 3)
            B, N, _ = qkv.shape
        q, k, v = qkv.split(
            [self.head_dim * self.num_heads, self.head_dim * self.num_heads, C], dim=-1)
    else:
        qk = self.qk(x).flatten(2).transpose(1, 2)
        v_t = self.v(x).flatten(2).transpose(1, 2)
        if self.area > 1:
            qk  = qk.reshape(B * self.area, N // self.area, self.head_dim * self.num_heads * 2)
            v_t = v_t.reshape(B * self.area, N // self.area, C)
            B, N, _ = qk.shape
        q, k = qk.split([self.head_dim * self.num_heads, self.head_dim * self.num_heads], dim=-1)
        v = v_t

    q = q.reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
    k = k.reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
    v = v.reshape(B, N, self.num_heads, -1).transpose(1, 2)
    x = F.scaled_dot_product_attention(q, k, v)
    x = x.transpose(1, 2).reshape(B, N, C)
    if self.area > 1:
        x = x.reshape(B // self.area, N * self.area, C)
    x = x.transpose(1, 2).reshape(B // self.area if self.area > 1 else B, C, H, W)
    x = self.pe(x) + x
    return self.proj(x)

import ultralytics.nn.modules.block as _blk
_blk.AAttn.forward = _patched_attn_forward
# ─────────────────────────────────────────────────────────────────────────────

from ultralytics import YOLO

app = Flask(__name__)

# Load the YOLOv8 model
try:
    model = YOLO('best.pt')
    print(f"✅ YOLOv8 model loaded. Classes: {len(model.names)}")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None

# Nutritional data per 100g for all 98 classes
nutritional_data = {
    'Adai': {"calories": 180, "protein": 8.0, "carbs": 28.0, "fat": 4.0, "fiber": 3.5, "vitamins": "B1, B6", "minerals": "Iron, Calcium"},
    'Ajwain Water': {"calories": 5, "protein": 0.2, "carbs": 1.0, "fat": 0.0, "fiber": 0.5, "vitamins": "C", "minerals": "Potassium"},
    'Apple': {"calories": 52, "protein": 0.3, "carbs": 14.0, "fat": 0.2, "fiber": 2.4, "vitamins": "C, K", "minerals": "Potassium"},
    'Avial': {"calories": 110, "protein": 2.5, "carbs": 12.0, "fat": 6.0, "fiber": 3.0, "vitamins": "A, C", "minerals": "Calcium, Iron"},
    'Baingan Bartha': {"calories": 90, "protein": 2.0, "carbs": 10.0, "fat": 5.0, "fiber": 3.5, "vitamins": "B6, C", "minerals": "Potassium, Manganese"},
    'Bajra Roti': {"calories": 200, "protein": 6.0, "carbs": 38.0, "fat": 3.5, "fiber": 4.0, "vitamins": "B1, B3", "minerals": "Iron, Magnesium"},
    'Beetroot chapathi': {"calories": 160, "protein": 5.0, "carbs": 30.0, "fat": 3.0, "fiber": 3.0, "vitamins": "A, C, K", "minerals": "Folate, Iron"},
    'Besan Chilla': {"calories": 150, "protein": 8.0, "carbs": 20.0, "fat": 5.0, "fiber": 3.0, "vitamins": "B6, B12", "minerals": "Iron, Zinc"},
    'Besan Dosa': {"calories": 140, "protein": 7.0, "carbs": 18.0, "fat": 5.0, "fiber": 2.5, "vitamins": "B6", "minerals": "Iron, Phosphorus"},
    'Bhindi Ki Sabzi': {"calories": 70, "protein": 2.0, "carbs": 8.0, "fat": 3.5, "fiber": 3.2, "vitamins": "C, K", "minerals": "Calcium, Magnesium"},
    'Boiled Egg': {"calories": 155, "protein": 13.0, "carbs": 1.1, "fat": 11.0, "fiber": 0.0, "vitamins": "D, B12", "minerals": "Iron, Zinc"},
    'Bread Omelette': {"calories": 220, "protein": 12.0, "carbs": 20.0, "fat": 10.0, "fiber": 1.0, "vitamins": "B12, D", "minerals": "Calcium, Iron"},
    'Brinjal Curry': {"calories": 85, "protein": 1.5, "carbs": 10.0, "fat": 4.5, "fiber": 3.0, "vitamins": "B1, B6", "minerals": "Potassium, Copper"},
    'Buttermilk': {"calories": 40, "protein": 3.3, "carbs": 5.0, "fat": 0.9, "fiber": 0.0, "vitamins": "B12, B2", "minerals": "Calcium, Phosphorus"},
    'Cabbage Stir Fry': {"calories": 60, "protein": 1.5, "carbs": 7.0, "fat": 3.0, "fiber": 2.5, "vitamins": "C, K", "minerals": "Calcium, Potassium"},
    'Chai': {"calories": 50, "protein": 1.5, "carbs": 8.0, "fat": 1.5, "fiber": 0.0, "vitamins": "B2", "minerals": "Calcium, Potassium"},
    'Chana Sundal': {"calories": 160, "protein": 8.5, "carbs": 25.0, "fat": 3.0, "fiber": 7.0, "vitamins": "B6, C", "minerals": "Iron, Folate"},
    'Chicken Biryani': {"calories": 230, "protein": 15.0, "carbs": 28.0, "fat": 8.0, "fiber": 1.5, "vitamins": "B12, B3", "minerals": "Iron, Zinc"},
    'Chicken Kheema': {"calories": 200, "protein": 18.0, "carbs": 5.0, "fat": 12.0, "fiber": 1.0, "vitamins": "B12, B6", "minerals": "Iron, Zinc"},
    'Coconut Chutney': {"calories": 180, "protein": 2.0, "carbs": 8.0, "fat": 16.0, "fiber": 5.0, "vitamins": "C", "minerals": "Manganese, Copper"},
    'Coriander Chutney': {"calories": 50, "protein": 2.0, "carbs": 7.0, "fat": 2.0, "fiber": 3.0, "vitamins": "A, C, K", "minerals": "Iron, Calcium"},
    'Cucumber Raita': {"calories": 55, "protein": 3.0, "carbs": 6.0, "fat": 1.5, "fiber": 0.5, "vitamins": "B12, C", "minerals": "Calcium, Potassium"},
    'Curd': {"calories": 98, "protein": 11.0, "carbs": 3.4, "fat": 4.3, "fiber": 0.0, "vitamins": "B12, B2", "minerals": "Calcium, Phosphorus"},
    'Curd Rice': {"calories": 130, "protein": 5.0, "carbs": 22.0, "fat": 3.0, "fiber": 0.5, "vitamins": "B12, B2", "minerals": "Calcium, Phosphorus"},
    'Dal Khichdi': {"calories": 120, "protein": 5.0, "carbs": 20.0, "fat": 3.0, "fiber": 2.0, "vitamins": "A, C", "minerals": "Iron, Calcium"},
    'Dal Paratha': {"calories": 210, "protein": 7.0, "carbs": 32.0, "fat": 7.0, "fiber": 3.5, "vitamins": "B1, B6", "minerals": "Iron, Magnesium"},
    'Dal Soup': {"calories": 90, "protein": 5.5, "carbs": 12.0, "fat": 2.0, "fiber": 3.0, "vitamins": "A, C", "minerals": "Iron, Potassium"},
    'Dosa': {"calories": 168, "protein": 3.9, "carbs": 32.0, "fat": 3.7, "fiber": 1.0, "vitamins": "B1, B2", "minerals": "Iron, Calcium"},
    'Egg Curry - Egg Kuzhambu': {"calories": 170, "protein": 11.0, "carbs": 8.0, "fat": 10.0, "fiber": 1.5, "vitamins": "D, B12", "minerals": "Iron, Selenium"},
    'Egg Rolls': {"calories": 200, "protein": 9.0, "carbs": 22.0, "fat": 9.0, "fiber": 1.0, "vitamins": "B12, A", "minerals": "Iron, Calcium"},
    'Flaxseeds': {"calories": 534, "protein": 18.0, "carbs": 29.0, "fat": 42.0, "fiber": 27.0, "vitamins": "B1, B6", "minerals": "Magnesium, Phosphorus"},
    'Foxtail Dosa': {"calories": 155, "protein": 4.5, "carbs": 28.0, "fat": 3.0, "fiber": 2.0, "vitamins": "B1, B3", "minerals": "Iron, Zinc"},
    'Fried Eggs': {"calories": 196, "protein": 13.6, "carbs": 0.4, "fat": 15.0, "fiber": 0.0, "vitamins": "D, B12", "minerals": "Selenium, Phosphorus"},
    'Green Chutney': {"calories": 45, "protein": 2.0, "carbs": 6.0, "fat": 1.5, "fiber": 2.5, "vitamins": "A, C, K", "minerals": "Iron, Calcium"},
    'Green Gram Sundal': {"calories": 145, "protein": 9.0, "carbs": 22.0, "fat": 2.5, "fiber": 7.5, "vitamins": "C, B6", "minerals": "Iron, Folate"},
    'Guava': {"calories": 68, "protein": 2.6, "carbs": 14.0, "fat": 1.0, "fiber": 5.4, "vitamins": "C, A", "minerals": "Potassium, Magnesium"},
    'Idiyappam': {"calories": 150, "protein": 3.0, "carbs": 30.0, "fat": 2.0, "fiber": 1.5, "vitamins": "B1", "minerals": "Calcium, Iron"},
    'Idli': {"calories": 58, "protein": 2.0, "carbs": 11.0, "fat": 0.4, "fiber": 0.8, "vitamins": "B1, B2", "minerals": "Iron, Calcium"},
    'Ivy gourd stir fry': {"calories": 65, "protein": 1.5, "carbs": 8.0, "fat": 3.0, "fiber": 2.5, "vitamins": "A, C", "minerals": "Calcium, Iron"},
    'Jeera Rice': {"calories": 170, "protein": 3.0, "carbs": 34.0, "fat": 3.5, "fiber": 1.0, "vitamins": "B1, B3", "minerals": "Iron, Magnesium"},
    'Jowar Roti': {"calories": 195, "protein": 6.5, "carbs": 38.0, "fat": 2.5, "fiber": 4.5, "vitamins": "B1, B3", "minerals": "Iron, Phosphorus"},
    'Kaddu -Pumpkin- Curry': {"calories": 75, "protein": 1.5, "carbs": 10.0, "fat": 3.5, "fiber": 2.0, "vitamins": "A, C", "minerals": "Potassium, Iron"},
    'Ladies Finger Fry': {"calories": 80, "protein": 2.0, "carbs": 9.0, "fat": 4.0, "fiber": 3.2, "vitamins": "C, K, B6", "minerals": "Calcium, Magnesium"},
    'Medu Vada': {"calories": 215, "protein": 7.0, "carbs": 28.0, "fat": 9.0, "fiber": 2.5, "vitamins": "B1, B6", "minerals": "Iron, Calcium"},
    'Milk Tea': {"calories": 55, "protein": 1.8, "carbs": 9.0, "fat": 1.5, "fiber": 0.0, "vitamins": "B2, B12", "minerals": "Calcium, Potassium"},
    'Mint Chutney': {"calories": 40, "protein": 2.0, "carbs": 5.0, "fat": 1.0, "fiber": 3.0, "vitamins": "A, C", "minerals": "Iron, Calcium"},
    'Mixed Nuts': {"calories": 607, "protein": 20.0, "carbs": 20.0, "fat": 54.0, "fiber": 7.0, "vitamins": "E, B1", "minerals": "Magnesium, Zinc"},
    'Mixed Veg Dosa': {"calories": 160, "protein": 4.0, "carbs": 28.0, "fat": 4.0, "fiber": 2.5, "vitamins": "A, C, B1", "minerals": "Iron, Calcium"},
    'Mooli Paratha': {"calories": 195, "protein": 5.0, "carbs": 32.0, "fat": 6.5, "fiber": 3.0, "vitamins": "C, B1", "minerals": "Calcium, Iron"},
    'Moong Dal Khichdi': {"calories": 110, "protein": 6.0, "carbs": 18.0, "fat": 2.5, "fiber": 2.5, "vitamins": "A, B6", "minerals": "Iron, Folate"},
    'Mushroom Gravy': {"calories": 95, "protein": 3.5, "carbs": 8.0, "fat": 6.0, "fiber": 2.0, "vitamins": "D, B2", "minerals": "Potassium, Selenium"},
    'Mutton Gravy': {"calories": 220, "protein": 20.0, "carbs": 5.0, "fat": 14.0, "fiber": 1.0, "vitamins": "B12, B6", "minerals": "Iron, Zinc"},
    'Naan': {"calories": 262, "protein": 8.7, "carbs": 45.0, "fat": 5.0, "fiber": 1.5, "vitamins": "B1, B3", "minerals": "Iron, Calcium"},
    'Neer Dosa': {"calories": 70, "protein": 2.0, "carbs": 14.0, "fat": 1.0, "fiber": 1.0, "vitamins": "B1", "minerals": "Calcium, Iron"},
    'Noodles': {"calories": 138, "protein": 4.5, "carbs": 25.0, "fat": 2.0, "fiber": 1.0, "vitamins": "B1, B3", "minerals": "Iron, Phosphorus"},
    'Onion Raita': {"calories": 60, "protein": 3.0, "carbs": 7.0, "fat": 1.5, "fiber": 0.5, "vitamins": "B12, C", "minerals": "Calcium, Potassium"},
    'Onion Tomato Sambar': {"calories": 65, "protein": 3.0, "carbs": 9.0, "fat": 2.0, "fiber": 3.0, "vitamins": "A, C", "minerals": "Iron, Potassium"},
    'Orange': {"calories": 47, "protein": 0.9, "carbs": 12.0, "fat": 0.1, "fiber": 2.4, "vitamins": "C, B1", "minerals": "Potassium, Calcium"},
    'Palak soup': {"calories": 55, "protein": 3.0, "carbs": 6.0, "fat": 2.0, "fiber": 2.5, "vitamins": "A, C, K", "minerals": "Iron, Calcium"},
    'Paneer Bhurji': {"calories": 195, "protein": 12.0, "carbs": 5.0, "fat": 14.0, "fiber": 1.0, "vitamins": "A, B12", "minerals": "Calcium, Phosphorus"},
    'Paneer Butter Masala': {"calories": 250, "protein": 11.0, "carbs": 12.0, "fat": 18.0, "fiber": 2.0, "vitamins": "A, B12", "minerals": "Calcium, Phosphorus"},
    'Paneer Curry': {"calories": 210, "protein": 10.0, "carbs": 10.0, "fat": 15.0, "fiber": 2.0, "vitamins": "A, B12", "minerals": "Calcium, Iron"},
    'Paneer Cutlet': {"calories": 235, "protein": 10.0, "carbs": 22.0, "fat": 12.0, "fiber": 2.0, "vitamins": "B12, A", "minerals": "Calcium, Iron"},
    'Peanut': {"calories": 567, "protein": 26.0, "carbs": 16.0, "fat": 49.0, "fiber": 8.5, "vitamins": "E, B3", "minerals": "Magnesium, Phosphorus"},
    'Peanut Chaat': {"calories": 350, "protein": 15.0, "carbs": 30.0, "fat": 20.0, "fiber": 6.0, "vitamins": "C, B3", "minerals": "Iron, Magnesium"},
    'Pear': {"calories": 57, "protein": 0.4, "carbs": 15.0, "fat": 0.1, "fiber": 3.1, "vitamins": "C, K", "minerals": "Potassium, Copper"},
    'Pesarattu Dosa': {"calories": 145, "protein": 8.5, "carbs": 22.0, "fat": 3.0, "fiber": 3.5, "vitamins": "B6, C", "minerals": "Iron, Folate"},
    'Phulka': {"calories": 150, "protein": 4.5, "carbs": 28.0, "fat": 2.5, "fiber": 2.5, "vitamins": "B1, B3", "minerals": "Iron, Magnesium"},
    'Poha Vada': {"calories": 185, "protein": 4.5, "carbs": 28.0, "fat": 7.0, "fiber": 2.0, "vitamins": "B1, B6", "minerals": "Iron, Calcium"},
    'Poha with Potatoes and Peas': {"calories": 160, "protein": 4.0, "carbs": 30.0, "fat": 3.5, "fiber": 2.5, "vitamins": "B1, C", "minerals": "Iron, Potassium"},
    'Prawn Curry': {"calories": 165, "protein": 18.0, "carbs": 6.0, "fat": 8.0, "fiber": 1.5, "vitamins": "B12, D", "minerals": "Selenium, Iodine"},
    'Prawns Fry': {"calories": 180, "protein": 20.0, "carbs": 5.0, "fat": 9.0, "fiber": 0.5, "vitamins": "B12, D", "minerals": "Selenium, Iron"},
    'Pumpkin Seed': {"calories": 559, "protein": 30.0, "carbs": 11.0, "fat": 49.0, "fiber": 6.0, "vitamins": "E, K", "minerals": "Magnesium, Zinc"},
    'Ragi Roti': {"calories": 185, "protein": 5.5, "carbs": 36.0, "fat": 2.5, "fiber": 4.0, "vitamins": "B1, B2", "minerals": "Calcium, Iron"},
    'Ragi Semiya': {"calories": 160, "protein": 4.0, "carbs": 32.0, "fat": 2.0, "fiber": 3.5, "vitamins": "B1", "minerals": "Calcium, Iron"},
    'Rasam': {"calories": 25, "protein": 1.0, "carbs": 5.0, "fat": 1.0, "fiber": 1.0, "vitamins": "C, A", "minerals": "Iron, Potassium"},
    'Rava Idli': {"calories": 130, "protein": 4.0, "carbs": 24.0, "fat": 3.0, "fiber": 1.0, "vitamins": "B1, B2", "minerals": "Iron, Calcium"},
    'Rava Upma': {"calories": 155, "protein": 4.0, "carbs": 28.0, "fat": 4.0, "fiber": 1.5, "vitamins": "B1, B3", "minerals": "Iron, Phosphorus"},
    'Rava Uttapam': {"calories": 165, "protein": 5.0, "carbs": 28.0, "fat": 5.0, "fiber": 2.0, "vitamins": "B1, C", "minerals": "Iron, Calcium"},
    'Rice': {"calories": 130, "protein": 2.7, "carbs": 28.0, "fat": 0.3, "fiber": 0.4, "vitamins": "B1, B3", "minerals": "Manganese, Selenium"},
    'Roti': {"calories": 150, "protein": 4.5, "carbs": 28.0, "fat": 2.5, "fiber": 2.5, "vitamins": "B1, B3", "minerals": "Iron, Magnesium"},
    'Samai Idli': {"calories": 105, "protein": 3.5, "carbs": 20.0, "fat": 1.5, "fiber": 2.0, "vitamins": "B1", "minerals": "Iron, Calcium"},
    'Sambar': {"calories": 75, "protein": 4.0, "carbs": 10.0, "fat": 2.5, "fiber": 3.5, "vitamins": "A, C", "minerals": "Iron, Potassium"},
    'Sauteed Mushroom': {"calories": 60, "protein": 2.5, "carbs": 5.0, "fat": 3.5, "fiber": 1.5, "vitamins": "D, B2", "minerals": "Potassium, Selenium"},
    'Simple Palak Curry': {"calories": 80, "protein": 3.0, "carbs": 8.0, "fat": 4.0, "fiber": 3.0, "vitamins": "A, C, K", "minerals": "Iron, Calcium"},
    'Soya Chunk Biryani': {"calories": 200, "protein": 10.0, "carbs": 35.0, "fat": 5.0, "fiber": 3.0, "vitamins": "A, C", "minerals": "Iron, Calcium"},
    'Spinach And Mushroom Stir fry': {"calories": 70, "protein": 3.5, "carbs": 6.0, "fat": 4.0, "fiber": 3.0, "vitamins": "A, C, D", "minerals": "Iron, Potassium"},
    'Sprouts': {"calories": 30, "protein": 3.5, "carbs": 4.0, "fat": 0.2, "fiber": 1.5, "vitamins": "C, K", "minerals": "Iron, Folate"},
    'Steamed Fish With Herbs': {"calories": 130, "protein": 22.0, "carbs": 2.0, "fat": 4.0, "fiber": 0.5, "vitamins": "D, B12", "minerals": "Selenium, Phosphorus"},
    'Tomato Rasam': {"calories": 30, "protein": 1.0, "carbs": 6.0, "fat": 0.8, "fiber": 1.2, "vitamins": "C, A", "minerals": "Potassium, Iron"},
    'Turmeric Fish Curry': {"calories": 155, "protein": 18.0, "carbs": 5.0, "fat": 7.0, "fiber": 1.0, "vitamins": "D, B12", "minerals": "Selenium, Iodine"},
    'Turmeric Milk': {"calories": 80, "protein": 4.0, "carbs": 10.0, "fat": 3.0, "fiber": 0.0, "vitamins": "D, B12", "minerals": "Calcium, Potassium"},
    'Veg Fried Rice': {"calories": 180, "protein": 4.0, "carbs": 32.0, "fat": 5.0, "fiber": 2.0, "vitamins": "A, B1", "minerals": "Iron, Manganese"},
    'Veg Kurma': {"calories": 120, "protein": 3.0, "carbs": 15.0, "fat": 8.0, "fiber": 2.0, "vitamins": "A, C", "minerals": "Calcium, Iron"},
    'Veg Pulao': {"calories": 165, "protein": 4.0, "carbs": 30.0, "fat": 4.0, "fiber": 2.5, "vitamins": "A, B1", "minerals": "Iron, Potassium"},
    'Vegetable Sandwich': {"calories": 190, "protein": 7.0, "carbs": 30.0, "fat": 5.0, "fiber": 3.5, "vitamins": "C, A", "minerals": "Calcium, Iron"},
    'Walnut': {"calories": 654, "protein": 15.0, "carbs": 14.0, "fat": 65.0, "fiber": 6.7, "vitamins": "E, B6", "minerals": "Magnesium, Phosphorus"},
    'Yogurt': {"calories": 59, "protein": 10.0, "carbs": 3.6, "fat": 0.4, "fiber": 0.0, "vitamins": "B12, B2", "minerals": "Calcium, Phosphorus"},
}

def get_nutrition(label):
    return nutritional_data.get(label, {
        "calories": 0, "protein": 0, "carbs": 0, "fat": 0,
        "fiber": 0, "vitamins": "N/A", "minerals": "N/A"
    })

def process_image(image: Image.Image):
    if model is None:
        return None, []

    # Run YOLO inference directly on PIL image
    results = model.predict(source=image, conf=0.25, imgsz=320, iou=0.45, verbose=False)
    detections = []

    # Draw on a copy
    img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    colors = [
        (255, 87, 51), (51, 255, 87), (51, 87, 255),
        (255, 200, 51), (200, 51, 255), (51, 255, 200)
    ]

    for result in results:
        boxes = result.boxes
        for i, box in enumerate(boxes):
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = model.names[cls]
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            color = colors[i % len(colors)]
            nutrition = get_nutrition(label)

            detections.append({
                'label': label,
                'confidence': round(conf * 100, 1),
                'box': [x1, y1, x2, y2],
                'nutrition': nutrition
            })

            # Draw box and label
            cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, 3)
            text = f"{label} {conf*100:.0f}%"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(img_bgr, (x1, y1 - th - 12), (x1 + tw + 8, y1), color, -1)
            cv2.putText(img_bgr, text, (x1 + 4, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    _, buffer = cv2.imencode('.jpg', img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    img_str = base64.b64encode(buffer).decode('utf-8')
    return img_str, detections


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if file.mimetype.startswith('image'):
        try:
            img = Image.open(file).convert('RGB')
            img_str, detections = process_image(img)
            if img_str is None:
                return jsonify({'error': 'Model not loaded'}), 500
            return jsonify({'image': img_str, 'detections': detections})
        except Exception as e:
            import traceback
            traceback.print_exc()
            return jsonify({'error': str(e)}), 400

    elif file.mimetype.startswith('video'):
        video_path = '/tmp/temp_video.mp4'
        try:
            file.save(video_path)
            cap = cv2.VideoCapture(video_path)
            frames, detections = [], []
            frame_count = 0
            while cap.isOpened() and frame_count < 60:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_count % 5 == 0:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    img = Image.fromarray(frame_rgb)
                    img_str, frame_dets = process_image(img)
                    if img_str:
                        frames.append(img_str)
                        for d in frame_dets:
                            if not any(x['label'] == d['label'] for x in detections):
                                detections.append(d)
                frame_count += 1
            cap.release()
            os.remove(video_path)
            return jsonify({'frames': frames, 'detections': detections})
        except Exception as e:
            if os.path.exists(video_path):
                os.remove(video_path)
            return jsonify({'error': str(e)}), 400

    return jsonify({'error': 'Unsupported file type'}), 400


if __name__ == '__main__':
    app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024
    app.run(debug=True, host='0.0.0.0', port=5000, use_reloader=False)
