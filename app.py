import cv2
import mediapipe as mp
import numpy as np
import time
import random
from flask import Flask, render_template_string, Response, jsonify, request
import threading
import json

app = Flask(__name__)

class RockPaperScissorsGame:
    def __init__(self):
        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Game state
        self.player_score = 0
        self.computer_score = 0
        self.current_gesture = "none"
        self.computer_gesture = "none"
        self.game_result = ""
        self.game_active = False
        self.countdown = 0
        self.last_detection_time = 0
        self.detection_stable = False
        
        # Video capture
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # Gesture detection parameters
        self.gesture_history = []
        self.gesture_stability_threshold = 5
        
    def detect_gesture(self, landmarks):
        """
        Detect rock, paper, or scissors gesture based on hand landmarks
        """
        # Get landmark coordinates
        thumb_tip = landmarks[4]
        thumb_ip = landmarks[3]
        
        index_tip = landmarks[8]
        index_pip = landmarks[6]
        index_mcp = landmarks[5]
        
        middle_tip = landmarks[12]
        middle_pip = landmarks[10]
        middle_mcp = landmarks[9]
        
        ring_tip = landmarks[16]
        ring_pip = landmarks[14]
        
        pinky_tip = landmarks[20]
        pinky_pip = landmarks[18]
        
        # Count extended fingers
        fingers_up = []
        
        # Thumb (check if thumb tip is to the right of thumb IP for right hand)
        if thumb_tip.x > thumb_ip.x:
            fingers_up.append(1)
        else:
            fingers_up.append(0)
            
        # Other fingers (check if tip is above PIP joint)
        finger_tips = [index_tip, middle_tip, ring_tip, pinky_tip]
        finger_pips = [index_pip, middle_pip, ring_pip, pinky_pip]
        
        for tip, pip in zip(finger_tips, finger_pips):
            if tip.y < pip.y:
                fingers_up.append(1)
            else:
                fingers_up.append(0)
        
        total_fingers = sum(fingers_up)
        
        # Determine gesture based on finger configuration
        if total_fingers == 0:
            return "rock"
        elif total_fingers == 5:
            return "paper"
        elif total_fingers == 2 and fingers_up[1] == 1 and fingers_up[2] == 1:
            return "scissors"
        else:
            # Additional check for scissors (index and middle up)
            if fingers_up[1] == 1 and fingers_up[2] == 1 and fingers_up[3] == 0 and fingers_up[4] == 0:
                return "scissors"
            elif total_fingers <= 2:
                return "rock"
            else:
                return "paper"
    
    def update_gesture_history(self, gesture):
        """
        Update gesture history for stability detection
        """
        self.gesture_history.append(gesture)
        if len(self.gesture_history) > self.gesture_stability_threshold:
            self.gesture_history.pop(0)
        
        # Check if gesture is stable
        if len(self.gesture_history) >= self.gesture_stability_threshold:
            if all(g == gesture for g in self.gesture_history):
                self.detection_stable = True
                return gesture
        
        self.detection_stable = False
        return "detecting..."
    
    def determine_winner(self, player, computer):
        """
        Determine the winner of the round
        """
        if player == computer:
            return "It's a tie!"
        elif (player == "rock" and computer == "scissors") or \
             (player == "paper" and computer == "rock") or \
             (player == "scissors" and computer == "paper"):
            self.player_score += 1
            return "You win!"
        else:
            self.computer_score += 1
            return "Computer wins!"
    
    def start_game_round(self):
        """
        Start a new game round with countdown
        """
        def countdown_thread():
            self.game_active = True
            self.current_gesture = "none"
            self.computer_gesture = "none"
            self.game_result = ""
            self.gesture_history = []
            
            # Countdown
            for i in range(3, 0, -1):
                self.countdown = i
                time.sleep(1)
            
            self.countdown = 0
            
            # Wait for gesture detection
            detection_start = time.time()
            gesture_detected = False
            
            while time.time() - detection_start < 3.0 and not gesture_detected:
                if self.detection_stable and self.current_gesture != "none":
                    gesture_detected = True
                time.sleep(0.1)
            
            # Generate computer choice
            choices = ["rock", "paper", "scissors"]
            self.computer_gesture = random.choice(choices)
            
            # Determine winner
            if gesture_detected:
                self.game_result = self.determine_winner(self.current_gesture, self.computer_gesture)
            else:
                self.game_result = "No gesture detected! Computer wins!"
                self.computer_score += 1
            
            self.game_active = False
            
        threading.Thread(target=countdown_thread, daemon=True).start()
    
    def generate_frames(self):
        """
        Generate video frames with hand detection and gesture recognition
        """
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process hands
            results = self.hands.process(rgb_frame)
            
            # Draw hand landmarks and detect gestures
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw landmarks
                    self.mp_drawing.draw_landmarks(
                        frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                    )
                    
                    # Detect gesture
                    gesture = self.detect_gesture(hand_landmarks.landmark)
                    stable_gesture = self.update_gesture_history(gesture)
                    
                    if self.detection_stable:
                        self.current_gesture = stable_gesture
                    
                    # Draw gesture text
                    cv2.putText(frame, f"Gesture: {stable_gesture}", 
                              (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            else:
                self.current_gesture = "none"
                self.gesture_history = []
                cv2.putText(frame, "No hand detected", 
                          (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # Draw game status
            if self.game_active:
                if self.countdown > 0:
                    status_text = f"Get ready... {self.countdown}"
                    color = (0, 255, 255)  # Yellow
                else:
                    status_text = "SHOOT! Show your gesture!"
                    color = (0, 255, 0)  # Green
                
                cv2.putText(frame, status_text, (10, 70), 
                          cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            
            # Draw scores
            cv2.putText(frame, f"Player: {self.player_score} | Computer: {self.computer_score}", 
                      (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Draw result
            if self.game_result:
                cv2.putText(frame, self.game_result, (10, 110), 
                          cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)
                cv2.putText(frame, f"You: {self.current_gesture} | Computer: {self.computer_gesture}", 
                          (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            
            # Encode frame
            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# Initialize game
game = RockPaperScissorsGame()

# HTML template (using the provided HTML)
HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Rock Paper Scissors - Gesture Detection</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            margin: 0;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            text-align: center;
        }
        .container {
            max-width: 1000px;
            margin: 0 auto;
        }
        h1 {
            color: #fff;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.5);
            margin-bottom: 30px;
        }
        .video-container {
            background: rgba(255,255,255,0.1);
            border-radius: 15px;
            padding: 20px;
            margin-bottom: 30px;
            box-shadow: 0 8px 32px rgba(0,0,0,0.3);
        }
        .video-feed {
            border-radius: 10px;
            box-shadow: 0 4px 20px rgba(0,0,0,0.3);
            max-width: 100%;
            height: auto;
        }
        .controls {
            display: flex;
            justify-content: center;
            gap: 20px;
            margin-bottom: 30px;
            flex-wrap: wrap;
        }
        button {
            background: linear-gradient(45deg, #ff6b6b, #ee5a24);
            color: white;
            border: none;
            padding: 15px 30px;
            font-size: 16px;
            font-weight: bold;
            border-radius: 25px;
            cursor: pointer;
            transition: all 0.3s ease;
            box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        }
        button:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(0,0,0,0.3);
        }
        button:active {
            transform: translateY(0);
        }
        .reset-btn {
            background: linear-gradient(45deg, #74b9ff, #0984e3);
        }
        .score-board {
            background: rgba(255,255,255,0.1);
            border-radius: 15px;
            padding: 20px;
            margin-bottom: 20px;
            display: flex;
            justify-content: space-around;
            align-items: center;
            box-shadow: 0 8px 32px rgba(0,0,0,0.3);
        }
        .score {
            font-size: 24px;
            font-weight: bold;
        }
        .instructions {
            background: rgba(255,255,255,0.1);
            border-radius: 15px;
            padding: 20px;
            text-align: left;
            box-shadow: 0 8px 32px rgba(0,0,0,0.3);
        }
        .gesture-icons {
            display: flex;
            justify-content: space-around;
            margin: 20px 0;
        }
        .gesture-icon {
            font-size: 48px;
            margin: 10px;
        }
        .status {
            font-size: 18px;
            margin: 10px 0;
            font-weight: bold;
        }
        @media (max-width: 768px) {
            .controls {
                flex-direction: column;
                align-items: center;
            }
            .score-board {
                flex-direction: column;
                gap: 10px;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🎮 Rock Paper Scissors - AI Gesture Detection</h1>
        
        <div class="score-board">
            <div class="score">
                <div>🏆 Player</div>
                <div id="player-score">0</div>
            </div>
            <div class="status" id="game-status">Ready to play!</div>
            <div class="score">
                <div>🤖 Computer</div>
                <div id="computer-score">0</div>
            </div>
        </div>
        
        <div class="video-container">
            <img src="/video_feed" class="video-feed" alt="Video Feed">
        </div>
        
        <div class="controls">
            <button onclick="startGame()" id="start-btn">🚀 Start Game</button>
            <button onclick="resetScore()" class="reset-btn">🔄 Reset Score</button>
        </div>
        
        <div class="instructions">
            <h3>📋 How to Play:</h3>
            <ul>
                <li><strong>Position your hand</strong> in front of the camera</li>
                <li><strong>Click "Start Game"</strong> to begin a round</li>
                <li><strong>Wait for the countdown</strong> (3, 2, 1...)</li>
                <li><strong>Show your gesture</strong> when you see "SHOOT!"</li>
                <li><strong>Hold the gesture</strong> for a moment to ensure detection</li>
            </ul>
            
            <h3>✋ Gestures:</h3>
            <div class="gesture-icons">
                <div>
                    <div class="gesture-icon">✊</div>
                    <div><strong>Rock:</strong> Closed fist</div>
                </div>
                <div>
                    <div class="gesture-icon">✋</div>
                    <div><strong>Paper:</strong> Open hand</div>
                </div>
                <div>
                    <div class="gesture-icon">✌️</div>
                    <div><strong>Scissors:</strong> Two fingers extended</div>
                </div>
            </div>
            
            <h3>🎯 Tips for Better Detection:</h3>
            <ul>
                <li>Keep your hand clearly visible in good lighting</li>
                <li>Make gestures distinct and hold them steady</li>
                <li>Ensure your entire hand is within the camera frame</li>
                <li>Wait for the full countdown before showing your gesture</li>
            </ul>
        </div>
    </div>

    <script>
        function startGame() {
            fetch('/start_game', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                }
            })
            .then(response => response.json())
            .then(data => {
                console.log('Game started:', data);
            });
        }
        
        function resetScore() {
            fetch('/reset_score', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                }
            })
            .then(response => response.json())
            .then(data => {
                console.log('Score reset:', data);
                updateDisplay();
            });
        }
        
        function updateDisplay() {
            fetch('/game_state')
                .then(response => response.json())
                .then(data => {
                    document.getElementById('player-score').textContent = data.player_score;
                    document.getElementById('computer-score').textContent = data.computer_score;
                    
                    let status = "Ready to play!";
                    if (data.game_active) {
                        if (data.countdown > 0) {
                            status = `Get ready... ${data.countdown}`;
                        } else {
                            status = "Show your gesture now!";
                        }
                    } else if (data.game_result) {
                        status = `${data.game_result} - You: ${data.player_gesture}, Computer: ${data.computer_gesture}`;
                    }
                    
                    document.getElementById('game-status').textContent = status;
                });
        }
        
        // Update display every 500ms
        setInterval(updateDisplay, 500);
        
        // Initial update
        updateDisplay();
    </script>
</body>
</html>"""

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/video_feed')
def video_feed():
    return Response(game.generate_frames(), 
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start_game', methods=['POST'])
def start_game():
    game.start_game_round()
    return jsonify({"status": "game_started"})

@app.route('/reset_score', methods=['POST'])
def reset_score():
    game.player_score = 0
    game.computer_score = 0
    game.game_result = ""
    game.current_gesture = "none"
    game.computer_gesture = "none"
    return jsonify({"status": "score_reset"})

@app.route('/game_state')
def game_state():
    return jsonify({
        "player_score": game.player_score,
        "computer_score": game.computer_score,
        "player_gesture": game.current_gesture,
        "computer_gesture": game.computer_gesture,
        "game_result": game.game_result,
        "game_active": game.game_active,
        "countdown": game.countdown
    })

if __name__ == '__main__':
    print("Starting Rock Paper Scissors Game...")
    print("Make sure your camera is connected!")
    print("Open http://localhost:5000 in your browser")
    
    try:
        app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
    finally:
        game.cap.release()
        cv2.destroyAllWindows()