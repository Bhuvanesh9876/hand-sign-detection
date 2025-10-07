import bluetooth
import tkinter as tk
from tkinter import messagebox
import pygame
import threading

class BluetoothAlertReceiver:
    def __init__(self, root):
        self.root = root
        self.root.title("Security Alert Receiver (Bluetooth)")
        self.root.geometry("400x300")
        
        # Initialize pygame for sound
        pygame.mixer.init()
        self.alert_sound = pygame.mixer.Sound("alert.wav")  # Add your sound file
        
        self.setup_ui()
        self.start_server()

    def setup_ui(self):
        self.status_label = tk.Label(self.root, text="Status: Initializing Bluetooth...", font=('Arial', 12))
        self.status_label.pack(pady=20)
        
        self.alert_text = tk.Text(self.root, height=10, width=50, state='disabled')
        self.alert_text.pack(padx=10, pady=10)
        
        self.clear_button = tk.Button(self.root, text="Clear Alerts", command=self.clear_alerts)
        self.clear_button.pack(pady=10)

    def clear_alerts(self):
        self.alert_text.config(state='normal')
        self.alert_text.delete(1.0, tk.END)
        self.alert_text.config(state='disabled')

    def start_server(self):
        threading.Thread(target=self.run_server, daemon=True).start()

    def run_server(self):
        uuid = "00001101-0000-1000-8000-00805F9B34FB"
        
        server_sock = bluetooth.BluetoothSocket(bluetooth.RFCOMM)
        server_sock.bind(("", bluetooth.PORT_ANY))
        server_sock.listen(1)
        port = server_sock.getsockname()[1]

        bluetooth.advertise_service(server_sock, "AlertReceiver",
                                  service_id=uuid,
                                  service_classes=[uuid, bluetooth.SERIAL_PORT_CLASS],
                                  profiles=[bluetooth.SERIAL_PORT_PROFILE])

        self.update_status(f"Waiting for connection on channel {port}...")
        
        try:
            client_sock, client_info = server_sock.accept()
            self.update_status(f"Connected to {client_info[0]}")
            
            while True:
                data = client_sock.recv(1024)
                if not data:
                    break
                alert = data.decode()
                self.handle_alert(alert)
                
        except Exception as e:
            self.update_status(f"Error: {str(e)}")
        finally:
            client_sock.close()
            server_sock.close()

    def handle_alert(self, alert):
        # Play sound
        self.alert_sound.play()
        
        # Flash window
        self.root.configure(background='red')
        self.root.after(200, lambda: self.root.configure(background='SystemButtonFace'))
        
        # Update UI
        self.alert_text.config(state='normal')
        self.alert_text.insert(tk.END, alert + "\n")
        self.alert_text.see(tk.END)
        self.alert_text.config(state='disabled')
        
        # Show popup
        self.root.after(0, lambda: messagebox.showwarning("SECURITY ALERT", alert))

    def update_status(self, message):
        self.root.after(0, lambda: self.status_label.config(text=f"Status: {message}"))

if __name__ == "__main__":
    root = tk.Tk()
    app = BluetoothAlertReceiver(root)
    root.mainloop()