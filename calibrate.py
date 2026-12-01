#!/usr/bin/env python3
"""
Calibration tool for Bingo Helper.
Run this to find the exact pixel coordinates for:
1. Game window position
2. Target ball spawn region (right side)
3. 5x5 Grid region
"""

import cv2
import numpy as np
import win32gui
import win32con
import sys

class Calibrator:
    def __init__(self):
        self.window_title = "Bingo"
        self.hwnd = None
        self.window_rect = None
        self.points = []
        self.mode = "window"  # window, target, grid
        
    def find_window(self, title_substring):
        """Find window by partial title match."""
        def callback(hwnd, results):
            if win32gui.IsWindowVisible(hwnd):
                title = win32gui.GetWindowText(hwnd)
                if title_substring.lower() in title.lower():
                    results.append((hwnd, title))
            return True
        
        results = []
        win32gui.EnumWindows(callback, results)
        
        if not results:
            print(f"No window found containing '{title_substring}'")
            return None
        
        # Pick largest
        best = max(results, key=lambda x: 
            (win32gui.GetWindowRect(x[0])[2] - win32gui.GetWindowRect(x[0])[0]) *
            (win32gui.GetWindowRect(x[0])[3] - win32gui.GetWindowRect(x[0])[1]))
        
        self.hwnd = best[0]
        self.window_rect = win32gui.GetWindowRect(self.hwnd)
        print(f"Found: '{best[1]}' (hwnd={self.hwnd})")
        print(f"Window rect: {self.window_rect}")
        return self.hwnd
    
    def capture_window(self):
        """Capture window using GDI."""
        if not self.hwnd:
            return None
        
        left, top, right, bottom = self.window_rect
        w, h = right - left, bottom - top
        
        hwnd_dc = win32gui.GetWindowDC(self.hwnd)
        mfc_dc = win32gui.CreateDCFromHandle(hwnd_dc)
        save_dc = mfc_dc.CreateCompatibleDC()
        
        bitmap = win32gui.CreateCompatibleBitmap(mfc_dc, w, h)
        save_dc.SelectObject(bitmap)
        save_dc.BitBlt((0, 0), (w, h), mfc_dc, (0, 0), win32con.SRCCOPY)
        
        bmp_info = bitmap.GetInfo()
        bmp_str = bitmap.GetBitmapBits(True)
        
        img = np.frombuffer(bmp_str, dtype=np.uint8).reshape(h, w, 4)
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        
        win32gui.DeleteObject(bitmap.GetHandle())
        save_dc.DeleteDC()
        mfc_dc.DeleteDC()
        win32gui.ReleaseDC(self.hwnd, hwnd_dc)
        
        return img
    
    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.points.append((x, y))
            print(f"Point {len(self.points)}: ({x}, {y})")
            
            if self.mode == "window":
                if len(self.points) == 2:
                    self.calibrate_window()
            elif self.mode == "target":
                if len(self.points) == 2:
                    self.calibrate_target()
            elif self.mode == "grid":
                if len(self.points) == 2:
                    self.calibrate_grid()
    
    def calibrate_window(self):
        """Calibrate window capture region."""
        (x1, y1), (x2, y2) = self.points
        x, y = min(x1, x2), min(y1, y2)
        w, h = abs(x2 - x1), abs(y2 - y1)
        
        print(f"\n=== WINDOW CAPTURE REGION ===")
        print(f"  capture_x = {x}")
        print(f"  capture_y = {y}")
        print(f"  capture_w = {w}")
        print(f"  capture_h = {h}")
        print(f"==============================\n")
        
        self.points = []
        self.mode = "target"
        print("Now click TWO corners of the TARGET BALL SPAWN region (right side big circle)")
    
    def calibrate_target(self):
        """Calibrate target ball spawn region."""
        (x1, y1), (x2, y2) = self.points
        x, y = min(x1, x2), min(y1, y2)
        w, h = abs(x2 - x1), abs(y2 - y1)
        
        print(f"\n=== TARGET SPAWN ROI ===")
        print(f"  target_x = {x}")
        print(f"  target_y = {y}")
        print(f"  target_w = {w}")
        print(f"  target_h = {h}")
        print(f"=========================\n")
        
        self.points = []
        self.mode = "grid"
        print("Now click TWO corners of the 5x5 GRID region")
    
    def calibrate_grid(self):
        """Calibrate grid region."""
        (x1, y1), (x2, y2) = self.points
        x, y = min(x1, x2), min(y1, y2)
        w, h = abs(x2 - x1), abs(y2 - y1)
        
        print(f"\n=== GRID ROI ===")
        print(f"  grid_x = {x}")
        print(f"  grid_y = {y}")
        print(f"  grid_w = {w}")
        print(f"  grid_h = {h}")
        print(f"===============\n")
        
        print("\n=== COMPLETE CONFIG ===")
        print(f"bingo_helper.exe --window \"{self.window_title}\" \\")
        print(f"  --capture-x {self.points[0][0] if False else x} --capture-y {y} --capture-w {w} --capture-h {h} \\")
        print(f"  --target-x {x} --target-y {y} --target-w {w} --target-h {h} \\")
        print(f"  --grid-x {x} --grid-y {y} --grid-w {w} --grid-h {h}")
        
        cv2.destroyAllWindows()
        sys.exit(0)
    
    def run(self):
        if len(sys.argv) > 1:
            self.window_title = sys.argv[1]
        
        print(f"Looking for window containing: '{self.window_title}'")
        if not self.find_window(self.window_title):
            return
        
        img = self.capture_window()
        if img is None:
            print("Failed to capture window")
            return
        
        cv2.namedWindow("Calibration", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Calibration", 1000, 700)
        cv2.setMouseCallback("Calibration", self.mouse_callback)
        
        print("\n=== CALIBRATION MODE ===")
        print("1. Click TWO corners of the GAME WINDOW CONTENT AREA (inside browser chrome)")
        print("   This defines the capture region.\n")
        
        while True:
            display = img.copy()
            
            # Draw instructions
            cv2.putText(display, f"Mode: {self.mode.upper()} - Click 2 corners", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Draw points
            for i, (px, py) in enumerate(self.points):
                cv2.circle(display, (px, py), 5, (0, 0, 255), -1)
                cv2.putText(display, str(i+1), (px+10, py), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            
            if len(self.points) == 2:
                (x1, y1), (x2, y2) = self.points
                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            cv2.imshow("Calibration", display)
            
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            elif key == ord('r'):  # Reset
                self.points = []
                print("Reset points")
        
        cv2.destroyAllWindows()

if __name__ == "__main__":
    try:
        import win32gui
        import win32con
    except ImportError:
        print("Install pywin32: pip install pywin32")
        sys.exit(1)
    
    cal = Calibrator()
    cal.run()