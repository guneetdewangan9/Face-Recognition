



import streamlit as st
import pandas as pd
import os
from datetime import datetime
from fpdf import FPDF

import firebase_admin
from firebase_admin import credentials, firestore

if not firebase_admin._apps:
    cred = credentials.Certificate("serviceAccountKey.json")
    firebase_admin.initialize_app(cred)
db = firestore.client()


st.set_page_config(page_title="Face Recognition Attendance Viewer", layout="centered")

st.title("📋 Face Recognition Attendance Viewer")

# List available attendance dates
attendance_files = [f for f in os.listdir("Attendance") if f.endswith(".csv")]
if not attendance_files:
    st.warning("No attendance records found.")
    st.stop()

# Extract dates from filenames
dates = [f.replace("Attendance_", "").replace(".csv", "") for f in attendance_files]
selected_date = st.selectbox("📅 Select a date", sorted(dates, reverse=True))

file_path = f"Attendance/Attendance_{selected_date}.csv"

try:
    df = pd.read_csv(file_path)
    # Split "Name_Roll" into two columns
    if "NAME" in df.columns:
        split_cols = df['NAME'].str.split("_", n=1, expand=True)
        df['NAME'] = split_cols[0]
        # df['ROLL'] = split_cols[1].fillna('not mentioned')
        if split_cols.shape[1] > 1:
            df['ROLL'] = split_cols[1].fillna('not mentioned')
        else:
            df['ROLL'] = 'not mentioned'


    st.success(f"✅ Attendance for {selected_date}")
    st.dataframe(df[['NAME', 'ROLL', 'TIME']], use_container_width=True)

    # CSV Download
    csv_data = df[['NAME', 'ROLL', 'TIME']].to_csv(index=False).encode('utf-8')
    st.download_button(
        label="⬇️ Download as CSV",
        data=csv_data,
        file_name=f"{selected_date}_attendance.csv",
        mime="text/csv"
    )

    # PDF Download
    def create_pdf(dataframe, filename):
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", size=12)

        # Title
        pdf.cell(200, 10, txt=f"Attendance for {selected_date}", ln=True, align='C')
        pdf.ln(10)

        # Header
        pdf.set_font("Arial", style='B', size=12)
        pdf.cell(60, 10, txt="Name", border=1)
        pdf.cell(40, 10, txt="Roll No", border=1)
        pdf.cell(60, 10, txt="Time", border=1)
        pdf.ln()

        # Rows
        pdf.set_font("Arial", size=12)
        for _, row in dataframe.iterrows():
            pdf.cell(60, 10, txt=str(row['NAME']), border=1)
            pdf.cell(40, 10, txt=str(row['ROLL']), border=1)
            pdf.cell(60, 10, txt=str(row['TIME']), border=1)
            pdf.ln()

        pdf.output(filename)

    pdf_filename = f"{selected_date}_attendance.pdf"
    create_pdf(df[['NAME', 'ROLL', 'TIME']], pdf_filename)
    with open(pdf_filename, "rb") as pdf_file:
        st.download_button(
            label="⬇️ Download as PDF",
            data=pdf_file,
            file_name=pdf_filename,
            mime="application/pdf"
        )

except FileNotFoundError:
    st.error("⚠️ Attendance file not found.")

# --- Corrected Cloud Attendance Viewer Block ---

st.markdown("---")
st.header("☁️ Cloud Attendance Viewer")

# Fetch available dates from Firestore
attendance_docs = db.collection("attendance").stream()
cloud_dates = [doc.id for doc in attendance_docs]

if not cloud_dates:
    st.warning("No cloud attendance records found.")
else:
    selected_cloud_date = st.selectbox("📆 Select a cloud attendance date", sorted(cloud_dates, reverse=True))

    records_ref = db.collection("attendance").document(selected_cloud_date).collection("records")
    records = records_ref.stream()

    data = []
    for r in records:
        d = r.to_dict()
        full_name = d.get("name") # This is the "NAME_ROLL" string
        time_stamp = d.get("time")

        # Split the name and roll number, handling potential missing roll
        split_name = full_name.split("_", 1)
        name_only = split_name[0]
        roll_no = split_name[1] if len(split_name) > 1 else 'not mentioned'

        data.append({"NAME": name_only, "ROLL": roll_no, "TIME": time_stamp})

    if data:
        df_cloud = pd.DataFrame(data)
        st.success(f"✅ Cloud Attendance for {selected_cloud_date}")
        # Ensure the correct columns are displayed
        st.dataframe(df_cloud[['NAME', 'ROLL', 'TIME']], use_container_width=True)
    else:
        st.warning("No records found for this date in cloud.")

# ---------------------------------------------