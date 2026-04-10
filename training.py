import customtkinter as ctk
import tkinter as tk
import threading
import time
import json
import os
import numpy as np
import mss
from roboflow import Roboflow
import cv2
import pygetwindow as gw

# ================= Settingss =================
API_KEY = "eePvicm58Tf35I6Ta63B"
MODEL_ID = "vsc_ai_detection"
VERSION = 4
SAVE_FILE = "ai_stats.json"
CONFIDENCE_LEVEL = 40
MODE = "both"   # "left", "right" of "both"
# ==========================================

def load_stats():
    if os.path.exists(SAVE_FILE):
        try:
            with open(SAVE_FILE, "r") as f:
                return json.load(f)
        except:
            return {"total_count": 0}
    return {"total_count": 0}

def save_stats(count):
    with open(SAVE_FILE, "w") as f:
        json.dump({"total_count": count}, f)


# Popup design
class Overlay(tk.Toplevel):
    def __init__(self, master):
        super().__init__(master)
        self.title("AI Overlay")
        self.state('zoomed')
        self.overrideredirect(True)
        self.wm_attributes("-topmost", True)
        self.wm_attributes("-transparentcolor", "white")

        self.canvas = tk.Canvas(self, bg="white", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        
        self.box = self.canvas.create_rectangle(
            0, 0, 0, 0, outline="red", width=4, state='hidden'
        )
        self.label = self.canvas.create_text(
            0, 0, text="", fill="red",
            font=("Arial", 14, "bold"), state='hidden'
        )

    def draw_detection(self, x, y, w, h, text):
        x1 = x - w/2
        y1 = y - h/2
        x2 = x + w/2
        y2 = y + h/2
        
        self.canvas.coords(self.box, x1, y1, x2, y2)
        self.canvas.itemconfigure(self.box, state='normal')
        self.canvas.coords(self.label, x1, y1-25)
        self.canvas.itemconfigure(self.label, text=text, state='normal')

    def clear(self):
        self.canvas.itemconfigure(self.box, state='hidden')
        self.canvas.itemconfigure(self.label, state='hidden')

class AI_Tracker_App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("VS Code AI Tracker")
        self.geometry("280x160+50+50")
        self.attributes('-topmost', True)
        ctk.set_appearance_mode("Dark")

        self.lbl_titel = ctk.CTkLabel(
            self, text="VS Code AI Tracker",
            font=("Roboto", 16, "bold")
        )
        self.lbl_titel.pack(pady=5)
        
        self.lbl_status = ctk.CTkLabel(
            self, text="Status: Starten...", text_color="orange"
        )
        self.lbl_status.pack()
        
        self.lbl_count = ctk.CTkLabel(
            self, text="Gebruik: 0",
            font=("Roboto", 24, "bold"), text_color="#4CC2FF"
        )
        self.lbl_count.pack(pady=5)
        
        self.show_overlay = ctk.BooleanVar(value=True)
        self.chk_overlay = ctk.CTkCheckBox(
            self, text="Toon Rode Box", variable=self.show_overlay
        )
        self.chk_overlay.pack(pady=5)

        self.stats = load_stats()
        self.count = self.stats["total_count"]
        self.lbl_count.configure(text=f"Gebruik: {self.count}")

        self.overlay = None
        self.after(1000, self.start_overlay)

        self.running = True
        self.thread = threading.Thread(target=self.run_ai_logic)
        self.thread.daemon = True
        self.thread.start()

    def start_overlay(self):
        self.overlay = Overlay(self)

    def run_ai_logic(self):
        print("Verbinden met Roboflow...")
        try:
            rf = Roboflow(api_key=API_KEY)
            project = rf.workspace().project(MODEL_ID)
            model = project.version(VERSION).model
            print("Model geladen! Klaar om te scannen.")
        except Exception as e:
            print(f"FOUT BIJ LADEN: {e}")
            return

        is_actief = False
        laatst_gezien = 0

        with mss.mss() as sct:
            monitor = sct.monitors[1]
            
            while self.running:
                # 1. VS Code focus check
                try:
                    active_window = gw.getActiveWindow()
                    window_title = active_window.title if active_window else ""
                except:
                    window_title = ""

                if "Visual Studio Code" not in window_title and "Code" not in window_title:
                    if self.overlay:
                        self.overlay.clear()
                    self.after(0, lambda: self.update_labels(
                        "Gepauzeerd (Geen VSC)", "gray"
                    ))
                    time.sleep(0.5)
                    continue

                # 2. Screenshot en predictions
                screenshot = sct.grab(monitor)
                frame = np.array(screenshot)
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                
                try:
                    result = model.predict(
                        frame_bgr,
                        confidence=CONFIDENCE_LEVEL,
                        overlap=30
                    ).json()
                except Exception:
                    continue

                detected = False
                det_x = det_y = det_w = det_h = 0
                scherm_w = frame.shape[1]
                scherm_h = frame.shape[0]

                for p in result["predictions"]:
                    w = p["width"]
                    h = p["height"]
                    confidence = p["confidence"]
                    x = p["x"]

                    print(
                        f"GEZIEN: {p['class']} | W: {w:.1f} | H: {h:.1f} | "
                        f"X: {x:.1f} | Conf: {confidence:.2f}"
                    )

                    # 1. Te breed (hele scherm/editor)
                    if w > 800:
                        print("❌ Te breed")
                        continue

                    # 2. Te klein (ruis)
                    if w < 50:
                        print("❌ Te klein")
                        continue

                    # 3. Positiezones
                    left_zone = scherm_w * 0.30   # links
                    right_zone = scherm_w * 0.70  # rechts

                    if MODE == "right":
                        if x < right_zone:
                            print("❌ Niet in rechterzone")
                            continue
                    elif MODE == "left":
                        if x > left_zone:
                            print("❌ Niet in linkerzone")
                            continue
                    elif MODE == "both":
                        in_left = x <= left_zone
                        in_right = x >= right_zone
                        if not (in_left or in_right):
                            print("❌ In middenzone (geen AI chat)")
                            continue

                    # 4. Confidence
                    if confidence < 0.7:
                        print("❌ Te lage confidence")
                        continue

                    print("✅ GEACCEPTEERD!")
                    detected = True
                    det_x, det_y = x, p["y"]
                    det_w, det_h = w, h
                    break

                nu = time.time()
                if detected:
                    if not is_actief:
                        if (nu - laatst_gezien) > 2:
                            self.count += 1
                            save_stats(self.count)
                        is_actief = True
                    laatst_gezien = nu

                    if self.show_overlay.get() and self.overlay:
                        px = (
                            "Links" if det_x < scherm_w / 3
                            else "Rechts" if det_x > scherm_w * 0.66
                            else "Midden"
                        )
                        py = (
                            "Boven" if det_y < scherm_h / 3
                            else "Onder" if det_y > scherm_h * 0.66
                            else "Midden"
                        )
                        self.overlay.draw_detection(
                            det_x, det_y, det_w, det_h, f"{px}-{py}"
                        )
                else:
                    is_actief = False
                    if self.overlay:
                        self.overlay.clear()

                msg = "ACTIEF: AI GEZIEN" if detected else "Zoeken..."
                col = "#00FF00" if detected else "orange"
                self.after(0, lambda m=msg, c=col: self.update_labels(m, c))

                time.sleep(0.05)

    def update_labels(self, status, color):
        self.lbl_status.configure(text=status, text_color=color)
        self.lbl_count.configure(text=f"Gebruik: {self.count}")

if __name__ == "__main__":
    app = AI_Tracker_App()
    app.mainloop()
