import cv2
import threading
import time
import tkinter as tk
from tkinter import ttk, simpledialog, messagebox
from PIL import Image, ImageTk
from ollama import chat
import markdown
from tkhtmlview import HTMLLabel
import face_detect
import face_embedding

class VisionApp:
    def __init__(self, window, window_title):
        self.window = window
        self.window.title(window_title)
        self.window.geometry("1600x850")
        self.window.configure(bg="#1e1e1e") # Dark theme

        # Load face recognition data at startup
        self.known_encodings, self.known_names = face_embedding.load_known_faces()
        self.current_frame = None
        self.is_capturing_face = False
        self.captured_face_encoding = None

        # --- GStreamer Pipeline ---
        self.vid = cv2.VideoCapture(0)
        self.vid.set(cv2.CAP_PROP_FRAME_WIDTH, 224)
        self.vid.set(cv2.CAP_PROP_FRAME_HEIGHT, 224)

        #self.vid = cv2.VideoCapture(self.gstreamer_pipeline(), cv2.CAP_GSTREAMER)

        # --- Layout Setup ---
        # Left Side: Camera Feed
        self.left_frame = tk.Frame(window, bg="#1e1e1e")
        self.left_frame.pack(side=tk.LEFT, padx=10, pady=10, expand=True)

        self.canvas = tk.Canvas(self.left_frame, width=1100, height=700, bg="black", highlightthickness=0)
        self.canvas.pack()

        # Right Side: Control Panel
        self.right_frame = tk.Frame(window, bg="#2d2d2d", width=450)
        self.right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=5, pady=5)

        # Title & Status
        tk.Label(self.right_frame, text="VISION CONTROL", font=("Arial", 16, "bold"), 
                 bg="#2d2d2d", fg="#ffffff").pack(pady=20)
        
        self.status_var = tk.StringVar(value="IDLE")
        self.status_label = tk.Label(self.right_frame, textvariable=self.status_var, 
                                     font=("Courier", 12, "bold"), bg="#2d2d2d", fg="#00ff00")
        self.status_label.pack(pady=5)

        # Markdown Output (The "Brain")
        tk.Label(self.right_frame, text="AI Analysis Output:", bg="#2d2d2d", fg="#aaaaaa").pack(anchor="w", padx=10)
        self.html_pane = HTMLLabel(self.right_frame, html="<h3 style='color:gray;'>Ready to analyze...</h3>", 
                                   width=40, height=20)
        self.html_pane.pack(padx=10, pady=10, fill="both", expand=True)

        # Control Buttons
        self.btn_analyze = tk.Button(self.right_frame, text="FORCE ANALYSIS", 
                                     bg="#007BFF", fg="white", font=("Arial", 12, "bold"),
                                     height=2, command=self.manual_trigger)
        self.btn_analyze.pack(fill=tk.X, padx=20, pady=10)

        self.btn_add_face = tk.Button(self.right_frame, text="ADD FACE EMBEDDING", 
                                      bg="#28a745", fg="white", font=("Arial", 10, "bold"),
                                      height=1, command=self.add_face_to_db)
        self.btn_add_face.pack(fill=tk.X, padx=20, pady=5)

        self.btn_reload_faces = tk.Button(self.right_frame, text="RELOAD FACES", 
                                          bg="#ffc107", fg="black", font=("Arial", 10, "bold"),
                                          height=1, command=self.reload_face_database)
        self.btn_reload_faces.pack(fill=tk.X, padx=20, pady=5)

        # Configuration
        self.is_analyzing = False
        self.analysis_interval = 10000 
        self.update_frame()
        self.auto_analyze_loop() 

        self.window.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.window.mainloop()

    def gstreamer_pipeline(self, w=1280, h=720, fps=30, flip=2):
        return (
            f"nvarguscamerasrc ! "
            f"video/x-raw(memory:NVMM), width={w}, height={h}, format=NV12, framerate={fps}/1 ! "
            f"nvvidconv flip-method={flip} ! "
            f"video/x-raw, format=BGRx ! "
            f"videoconvert ! "
            f"video/x-raw, format=BGR ! appsink"
        )

    def update_frame(self):
        ret, frame = self.vid.read()
        if ret:
            self.current_frame = frame.copy()
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # Resize for the canvas while maintaining aspect ratio
            img_pil = Image.fromarray(img_rgb).resize((1100, 700))
            self.photo = ImageTk.PhotoImage(image=img_pil)
            self.canvas.create_image(0, 0, image=self.photo, anchor=tk.NW)
        self.window.after(15, self.update_frame)

    def manual_trigger(self):
        """Allows user to skip the countdown and analyze immediately"""
        if not self.is_analyzing:
            self.status_var.set("FORCE TRIGGERING...")
            self.run_ai_thread()

    def auto_analyze_loop(self):
        if not self.is_analyzing:
            self.run_ai_thread()

    def run_ai_thread(self):
        self.is_analyzing = True
        self.status_label.config(fg="#ffcc00") # Warning yellow
        self.status_var.set("🤖 THINKING...")
        thread = threading.Thread(target=self.run_ai_task, daemon=True)
        thread.start()

    def run_ai_task(self):
        try:
            if self.current_frame is None:
                raise Exception("No frame captured yet")
            gray_frame = cv2.cvtColor(self.current_frame, cv2.COLOR_BGR2GRAY) 
            cv2.imwrite('snapshot.jpg', gray_frame)
            start_time = time.time()
            
            # --- FACE DETECTION & RECOGNITION PIPELINE ---
            face_locations, face_encodings, num_faces = face_detect.detect_faces(self.current_frame)
            face_info = ""
            
            if num_faces > 0:
                face_details = []
                for face_encoding in face_encodings:
                    name, is_recognized = face_embedding.recognize_face(
                        face_encoding, 
                        self.known_encodings, 
                        self.known_names
                    )
                    info_text = face_embedding.get_face_info_text(name, is_recognized)
                    face_details.append(info_text)
                
                face_info = f"\n### 👤 Face Recognition\n" + "\n".join(face_details) + "\n"
            else:
                face_info = "\n### 👤 Face Recognition\nℹ️ No faces detected in frame\n"
            
            # --- CALL VLM ---
            vlm_prompt = f"""Analyze this image. Use MD bullet points.

{face_info}
---

Please provide your analysis:"""
            
            response = chat(
                    model='gemma4:e2b',
                messages=[{'role': 'user', 'content': vlm_prompt, 'images': ['snapshot.jpg']}]
            )
            
            duration = time.time() - start_time
            content = response.message.content or response.message.thinking
            
            # Format Markdown
            md_text = f"### ⏱️ Latency: `{duration:.2f}s`  \n\n---\n{face_info}\n{content}"
            html_content = markdown.markdown(md_text)
            styled_html = f"<body style='background-color:#ffffff; font-family:sans-serif; font-size:12px;'>{html_content}</body>"

            self.window.after(0, self.update_display, styled_html)
        except Exception as e:
            self.window.after(0, self.update_display, f"<p style='color:red;'>Error: {e}</p>")
        finally:
            self.is_analyzing = False
            self.window.after(0, lambda: self.countdown(self.analysis_interval))

    def add_face_to_db(self):
        """Capture face from current frame and add to database"""
        if self.current_frame is None:
            messagebox.showwarning("Warning", "No frame available. Please wait for camera to initialize.")
            return
        
        try:
            # Detect face in current frame
            face_locations, face_encodings, num_faces = face_detect.detect_faces(self.current_frame)
            
            if num_faces == 0:
                messagebox.showwarning("Warning", "No face detected in current frame!")
                return
            
            if num_faces > 1:
                messagebox.showwarning("Warning", "Multiple faces detected. Please show only one face.")
                return
            
            # Get name from user
            name = simpledialog.askstring("Add Face", "Enter the person's name:")
            if name is None or name.strip() == "":
                return
            
            # Save face encoding
            face_encoding = face_encodings[0]
            if face_embedding.add_face_embedding(name.strip(), face_encoding):
                # Reload face database
                self.reload_face_database()
                messagebox.showinfo("Success", f"Face '{name}' added to database!")
            else:
                messagebox.showerror("Error", "Failed to save face embedding.")
        
        except Exception as e:
            messagebox.showerror("Error", f"Failed to add face: {str(e)}")

    def reload_face_database(self):
        """Reload known faces from disk"""
        try:
            self.known_encodings, self.known_names = face_embedding.load_known_faces()
            faces_count = len(self.known_names)
            self.status_label.config(fg="#00ff00")
            self.status_var.set(f"READY - {faces_count} face(s) in DB")
            messagebox.showinfo("Info", f"Face database reloaded!\nKnown faces: {faces_count}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to reload faces: {str(e)}")

    def countdown(self, remaining):
        if remaining > 0 and not self.is_analyzing:
            self.status_label.config(fg="#00ff00") # Ready green
            self.status_var.set(f"NEXT IN {remaining}s")
            self._timer_job = self.window.after(1000, self.countdown, remaining - 1)
        elif remaining <= 0:
            self.auto_analyze_loop()

    def update_display(self, html_text):
        self.html_pane.set_html(html_text)

    def on_closing(self):
        if self.vid.isOpened(): 
            self.vid.release()
        self.window.destroy()

if __name__ == "__main__":
    VisionApp(tk.Tk(), "Qwen3-VL Advanced Monitor")
