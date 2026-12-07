# lab-face-recognition

จำแนกใบหน้าด้วย Machine Learning แบบคลาสสิกบนชุดข้อมูล Olivetti Faces เปรียบเทียบอัลกอริทึม 5 ตัว แล้วเลือกตัวที่ดีที่สุดมาทำนายรูปภาพใหม่

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/beesurangk/lab-face-recognition/blob/main/Lab10_2_Simple_MachineLearning_Face_Recognition.ipynb)

## ชุดข้อมูล

Olivetti Faces (AT&T Laboratories Cambridge) โหลดผ่าน `sklearn.datasets.fetch_olivetti_faces`

| รายการ | ค่า |
| --- | --- |
| จำนวนรูป | 400 |
| จำนวนคน | 40 คน คนละ 10 รูป |
| ขนาดภาพ | 64 x 64 พิกเซล ขาวดำ |
| จำนวนฟีเจอร์ | 4096 (1 พิกเซล = 1 ฟีเจอร์) |
| ช่วงค่าพิกเซล | 0.0 - 1.0 |

## ขั้นตอนการทำงาน

1. โหลดชุดข้อมูลและแสดงรูปตัวอย่าง 50 รูปแรก
2. แบ่งข้อมูล train 80% / test 20% แบบ stratified
3. สอนและวัดผลโมเดล 5 ตัวด้วยข้อมูลชุดเดียวกัน
4. เลือกโมเดลที่ได้ accuracy สูงสุด
5. นำรูปภาพภายนอกมาแปลงเป็นเวกเตอร์ 4096 มิติ แล้วทำนาย

## ผลการเปรียบเทียบโมเดล

| โมเดล | Accuracy |
| --- | --- |
| KNN | 0.9000 |
| Decision Tree | 0.6250 |
| **SVM (SVC)** | **0.9750** |
| GaussianNB | 0.8875 |
| MultinomialNB | 0.8875 |

SVM ให้ผลดีที่สุด จึงถูกเลือกเป็น best model

ตัวเลขอาจเปลี่ยนเล็กน้อยในแต่ละครั้งที่รัน เพราะ `train_test_split` ไม่ได้กำหนด `random_state`

## การเตรียมรูปภาพสำหรับทำนาย

รูปที่นำมาทำนายต้องแปลงให้ตรงกับข้อมูลที่ใช้สอน มิฉะนั้นผลทำนายจะไม่มีความหมาย

- แปลงเป็นภาพขาวดำ
- ย่อขนาดเป็น 64 x 64
- สเกลค่าพิกเซลเป็นช่วง 0.0 - 1.0 (หารด้วย 255)
- คลี่เป็นเวกเตอร์ 4096 ด้วย `flatten().reshape(1, -1)`

## วิธีรัน

เปิดบน Google Colab ผ่านปุ่มด้านบน หรือรันบนเครื่องตัวเอง

```bash
pip install -r requirements.txt
jupyter notebook Lab10_2_Simple_MachineLearning_Face_Recognition.ipynb
```

เซลล์สุดท้ายต้องมีไฟล์ `faceimage.png` ขนาด 64x64 อยู่ในโฟลเดอร์เดียวกัน (ไม่ได้รวมไว้ใน repo นี้)

## ข้อจำกัด

โมเดลรู้จักเฉพาะ 40 คนในชุดข้อมูลเท่านั้น หากป้อนรูปของคนนอกชุดข้อมูล โมเดลจะยังตอบเป็นเลข 0-39 อยู่ดี เพราะไม่มีตัวเลือกว่าไม่รู้จัก
