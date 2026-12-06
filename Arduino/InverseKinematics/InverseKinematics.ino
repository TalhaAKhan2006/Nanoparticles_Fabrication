/*
 * ============================================================================
 * Lynxmotion AL5D Robotic Arm - Inverse Kinematics & Smooth Motion Controller
 * ============================================================================
 * This sketch:
 *   1. Accepts Cartesian target coordinates (X, Y, Z in meters or mm) and 
 *      an optional pitch angle (degrees) via Serial Monitor.
 *   2. Analytically computes the 4-DOF Inverse Kinematics in closed form (O(1))
 *      matching the standard DH model from 'DHTable.py'.
 *   3. Converts the DH angles to physical servo angles (0 - 180 deg) using the
 *      calibrated mapping from 'ForwardKinematics.ino'.
 *   4. Validates workspace reachability and hardware servo limits.
 *   5. Smoothly glides each servo non-instantaneously to prevent arm jerking.
 *
 * Pin Connections:
 *   - Pin 2: Base Servo      (Joint 1)
 *   - Pin 3: Shoulder Servo  (Joint 2)
 *   - Pin 4: Elbow Servo     (Joint 3)
 *   - Pin 5: Wrist Servo     (Joint 4)
 *   - Pin 6: Gripper Servo   (Joint 5)
 *
 * Serial Monitor Settings:
 *   - Baud rate: 115200
 *   - Line ending: Both NL & CR (or Newline)
 * ============================================================================
 */

#include <Servo.h>

// ============================================================================
// 1. HARDWARE CONFIGURATION & PIN ASSIGNMENTS
// ============================================================================
const int NUM_SERVOS = 5;
const int SERVO_PINS[NUM_SERVOS] = {2, 3, 4, 5, 6};
Servo servos[NUM_SERVOS];

// ============================================================================
// 2. DH PARAMETERS (meters & radians, matching DHTable.py)
// ============================================================================
const float a_param[4]     = { 0.0, 0.147, 0.17255, 0.088 };
const float d_param[4]     = { 0.07, 0.0, 0.0, 0.0 };
const float alpha_param[4] = { PI / 2.0, 0.0, 0.0, 0.0 };

// Maximum extension reach from shoulder joint
const float R_MAX = a_param[1] + a_param[2] + a_param[3]; // 0.40755 m
const float R_MIN = a_param[2] - a_param[1];               // 0.02555 m

// ============================================================================
// 3. DH-TO-SERVO CALIBRATION MAPPING
// ============================================================================
// Verified correlation: DH [0, 0, 0, 0] -> Servos [0, 180, 180, 90, 90]
// Formula: ServoAngle_i = SERVO_ZERO[i] + SERVO_DIR[i] * DH_Theta_i
const float SERVO_ZERO[NUM_SERVOS] = { 0.0, 180.0, 180.0, 90.0, 90.0 };
const float SERVO_DIR[4]          = { 1.0,  -1.0,   1.0,  1.0 };

// Safe physical limits for servos
const float SERVO_MIN_LIMIT[NUM_SERVOS] = { 0.0,   0.0,   0.0,   0.0,   0.0 };
const float SERVO_MAX_LIMIT[NUM_SERVOS] = { 180.0, 180.0, 180.0, 180.0, 180.0 };

// ============================================================================
// 4. SMOOTH MOTION CONTROLLER (NON-INSTANTANEOUS)
// ============================================================================
// Update rate: every 20 ms (50 Hz, standard servo rate)
const unsigned long STEP_INTERVAL_MS = 20;
unsigned long lastStepTime = 0;

// Degrees per step (1.0 deg / 20 ms = 50 deg/second glide speed)
float stepSizeDeg = 1.0;

// Initial state: Default Completely Vertical Arm (DH: [0, 90, 0, 0])
float currentJointDeg[4]          = { 0.0, 90.0, 0.0, 0.0 };
float currentServoAngle[NUM_SERVOS] = { 0.0, 90.0, 180.0, 90.0, 90.0 };
float targetServoAngle[NUM_SERVOS]  = { 0.0, 90.0, 180.0, 90.0, 90.0 };

String inputString = "";

// ============================================================================
// 5. INVERSE KINEMATICS (ANALYTICAL CLOSED-FORM)
// ============================================================================

/**
 * Solves 4-DOF Inverse Kinematics for target (x, y, z) and pitch angle (degrees).
 * Returns true if the position is reachable and within hardware servo limits.
 */
bool solveIKFixedPitch(float x, float y, float z, float pitch_deg, float out_theta[4], float out_servo[4]) {
  float phi = pitch_deg * (PI / 180.0);

  // 1. Base Joint Angle (theta1)
  float r = sqrt(x * x + y * y);
  float theta1 = (r < 1e-5) ? 0.0 : atan2(y, x);

  // 2. Wrist Center Position in radial-vertical plane (rw, zw)
  float rw = r - a_param[3] * cos(phi);
  float zw = (z - d_param[0]) - a_param[3] * sin(phi);

  // 3. Elbow Joint Angle (theta3) using Law of Cosines
  float D_sq = rw * rw + zw * zw;
  float D = sqrt(D_sq);

  float maxReach = a_param[1] + a_param[2];
  float minReach = fabs(a_param[1] - a_param[2]);

  // Check reachability with 0.5 mm tolerance on boundaries
  if (D > maxReach + 0.0005 || D < minReach - 0.0005) {
    return false; // Out of reach
  }

  float cos_theta3 = (D_sq - a_param[1] * a_param[1] - a_param[2] * a_param[2]) / (2.0 * a_param[1] * a_param[2]);
  cos_theta3 = constrain(cos_theta3, -1.0, 1.0);

  // AL5D elbow is elbow-down (theta3 <= 0) to match physical servo range [0, 180 deg]
  float sin_theta3 = -sqrt(1.0 - cos_theta3 * cos_theta3);
  float theta3 = atan2(sin_theta3, cos_theta3);

  // 4. Shoulder Joint Angle (theta2)
  float k1 = a_param[1] + a_param[2] * cos_theta3;
  float k2 = a_param[2] * sin_theta3;
  float theta2 = atan2(k1 * zw - k2 * rw, k1 * rw + k2 * zw);

  // 5. Wrist Joint Angle (theta4)
  float theta4 = phi - (theta2 + theta3);

  // Convert angles to degrees
  out_theta[0] = theta1 * (180.0 / PI);
  out_theta[1] = theta2 * (180.0 / PI);
  out_theta[2] = theta3 * (180.0 / PI);
  out_theta[3] = theta4 * (180.0 / PI);

  // Compute physical servo angles
  for (int i = 0; i < 4; i++) {
    out_servo[i] = SERVO_ZERO[i] + SERVO_DIR[i] * out_theta[i];
    // Check servo physical boundaries [0, 180 deg]
    if (out_servo[i] < SERVO_MIN_LIMIT[i] - 0.5 || out_servo[i] > SERVO_MAX_LIMIT[i] + 0.5) {
      return false; // Violates hardware servo limits
    }
  }

  return true;
}

/**
 * Auto-pitch solver: if pitch is not specified, searches candidate pitch angles
 * (prioritizing 0° horizontal, then -90° to +90°) to find a solution within servo limits.
 */
bool solveIKAuto(float x, float y, float z, float out_theta[4], float out_servo[4], float &found_pitch) {
  // Candidate pitch angles to evaluate
  const float candidates[] = { 0.0, -15.0, -30.0, -45.0, -60.0, -75.0, -90.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0 };
  const int numCandidates = sizeof(candidates) / sizeof(candidates[0]);

  for (int i = 0; i < numCandidates; i++) {
    if (solveIKFixedPitch(x, y, z, candidates[i], out_theta, out_servo)) {
      found_pitch = candidates[i];
      return true;
    }
  }
  return false;
}

// ============================================================================
// 6. FORWARD KINEMATICS (VERIFICATION)
// ============================================================================
void forwardKinematics(const float theta_deg[4], float &actual_x, float &actual_y, float &actual_z) {
  float th1 = theta_deg[0] * (PI / 180.0);
  float th2 = theta_deg[1] * (PI / 180.0);
  float th3 = theta_deg[2] * (PI / 180.0);
  float th4 = theta_deg[3] * (PI / 180.0);

  float phi = th2 + th3 + th4;
  float r = a_param[1] * cos(th2) + a_param[2] * cos(th2 + th3) + a_param[3] * cos(phi);
  
  actual_x = r * cos(th1);
  actual_y = r * sin(th1);
  actual_z = d_param[0] + a_param[1] * sin(th2) + a_param[2] * sin(th2 + th3) + a_param[3] * sin(phi);
}

// ============================================================================
// 7. SMOOTH INTERPOLATION & MOTION EXECUTION
// ============================================================================
void updateServosSmooth() {
  unsigned long now = millis();
  if (now - lastStepTime < STEP_INTERVAL_MS) {
    return;
  }
  lastStepTime = now;

  for (int i = 0; i < NUM_SERVOS; i++) {
    if (currentServoAngle[i] < targetServoAngle[i]) {
      currentServoAngle[i] += stepSizeDeg;
      if (currentServoAngle[i] > targetServoAngle[i]) {
        currentServoAngle[i] = targetServoAngle[i];
      }
      servos[i].write((int)round(currentServoAngle[i]));
    } else if (currentServoAngle[i] > targetServoAngle[i]) {
      currentServoAngle[i] -= stepSizeDeg;
      if (currentServoAngle[i] < targetServoAngle[i]) {
        currentServoAngle[i] = targetServoAngle[i];
      }
      servos[i].write((int)round(currentServoAngle[i]));
    }
  }
}

// ============================================================================
// 8. PRINT KINEMATICS & SERVO STATUS
// ============================================================================
void printResults(float target_x, float target_y, float target_z, float pitch,
                  const float theta_deg[4], const float servo_deg[4]) {
  Serial.println(F("\n=================================================="));
  Serial.println(F("           INVERSE KINEMATICS SOLUTION            "));
  Serial.println(F("=================================================="));

  Serial.println(F("Target Position (TCP):"));
  Serial.print(F("  X:     ")); Serial.print(target_x, 4); Serial.print(F(" m  (")); Serial.print(target_x * 1000.0, 1); Serial.println(F(" mm)"));
  Serial.print(F("  Y:     ")); Serial.print(target_y, 4); Serial.print(F(" m  (")); Serial.print(target_y * 1000.0, 1); Serial.println(F(" mm)"));
  Serial.print(F("  Z:     ")); Serial.print(target_z, 4); Serial.print(F(" m  (")); Serial.print(target_z * 1000.0, 1); Serial.println(F(" mm)"));
  Serial.print(F("  Pitch: ")); Serial.print(pitch, 1); Serial.println(F(" deg"));

  Serial.println(F("\nCalculated DH Joint Angles:"));
  Serial.print(F("  Theta 1 (Base):     ")); Serial.print(theta_deg[0], 2); Serial.println(F(" deg"));
  Serial.print(F("  Theta 2 (Shoulder): ")); Serial.print(theta_deg[1], 2); Serial.println(F(" deg"));
  Serial.print(F("  Theta 3 (Elbow):    ")); Serial.print(theta_deg[2], 2); Serial.println(F(" deg"));
  Serial.print(F("  Theta 4 (Wrist):    ")); Serial.print(theta_deg[3], 2); Serial.println(F(" deg"));

  Serial.println(F("\nTarget Physical Servo Angles (0-180 deg):"));
  Serial.print(F("  Servo 1 (Base):     ")); Serial.print((int)round(servo_deg[0])); Serial.println(F(" deg"));
  Serial.print(F("  Servo 2 (Shoulder): ")); Serial.print((int)round(servo_deg[1])); Serial.println(F(" deg"));
  Serial.print(F("  Servo 3 (Elbow):    ")); Serial.print((int)round(servo_deg[2])); Serial.println(F(" deg"));
  Serial.print(F("  Servo 4 (Wrist):    ")); Serial.print((int)round(servo_deg[3])); Serial.println(F(" deg"));
  Serial.print(F("  Servo 5 (Gripper):  ")); Serial.print((int)round(targetServoAngle[4])); Serial.println(F(" deg"));

  // Forward Kinematics verification
  float actual_x, actual_y, actual_z;
  forwardKinematics(theta_deg, actual_x, actual_y, actual_z);
  float err_mm = sqrt(pow(actual_x - target_x, 2) + pow(actual_y - target_y, 2) + pow(actual_z - target_z, 2)) * 1000.0;
  Serial.print(F("\nFK Verification Position Error: "));
  Serial.print(err_mm, 4);
  Serial.println(F(" mm"));

  Serial.println(F("=================================================="));
  Serial.println(F("Gliding smoothly to target position..."));
}

// ============================================================================
// 9. SETUP
// ============================================================================
void setup() {
  Serial.begin(115200);

  // Attach all servos and initialize them to the vertical pose
  for (int i = 0; i < NUM_SERVOS; i++) {
    servos[i].attach(SERVO_PINS[i]);
    servos[i].write((int)round(currentServoAngle[i]));
  }

  delay(600);

  Serial.println(F("\n=================================================="));
  Serial.println(F("   AL5D ARM - INVERSE KINEMATICS CONTROLLER       "));
  Serial.println(F("=================================================="));
  Serial.println(F("Arm initialized to default COMPLETELY VERTICAL pose:"));
  Serial.println(F("  DH Angles:    [ 0, 90, 0, 0 ]"));
  Serial.println(F("  Servo Angles: [ 0, 90, 180, 90, 90 ]"));

  Serial.println(F("\n--- COMMANDS ---"));
  Serial.println(F("  - Move:               'x y z pitch' (e.g. '0.25 0.10 0.15 0')"));
  Serial.println(F("  - Move (Auto Pitch):  'x y z'       (e.g. '0.25 0.10 0.15')"));
  Serial.println(F("  - Millimeters input:  '250 100 150 0' (auto-detected if > 2)"));
  Serial.println(F("  - Vertical pose:      'vert'"));
  Serial.println(F("  - Horizontal pose:    'horiz'"));
  Serial.println(F("  - Gripper control:    'g <angle>' (e.g. 'g 120')"));
  Serial.println(F("  - Speed adjust:       'speed <deg_per_step>' (e.g. 'speed 0.5')"));
  Serial.println(F("--------------------------------------------------"));
}

// ============================================================================
// 10. MAIN LOOP
// ============================================================================
void loop() {
  // 1. Process incoming Serial commands
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      inputString.trim();
      if (inputString.length() > 0) {

        // Command: 'vert' -> Vertical pose
        if (inputString.equalsIgnoreCase("vert")) {
          float angles[4] = { 0.0, 90.0, 0.0, 0.0 };
          float servosOut[4] = { 0.0, 90.0, 180.0, 90.0 };
          for (int i = 0; i < 4; i++) {
            currentJointDeg[i] = angles[i];
            targetServoAngle[i] = servosOut[i];
          }
          printResults(0.0, 0.0, 0.4776, 90.0, angles, servosOut);
        }
        // Command: 'horiz' -> Horizontal forward pose
        else if (inputString.equalsIgnoreCase("horiz")) {
          float angles[4] = { 0.0, 0.0, 0.0, 0.0 };
          float servosOut[4] = { 0.0, 180.0, 180.0, 90.0 };
          for (int i = 0; i < 4; i++) {
            currentJointDeg[i] = angles[i];
            targetServoAngle[i] = servosOut[i];
          }
          printResults(0.4075, 0.0, 0.0700, 0.0, angles, servosOut);
        }
        // Command: 'speed <val>'
        else if (inputString.startsWith("speed ") || inputString.startsWith("SPEED ")) {
          float spd = inputString.substring(6).toFloat();
          if (spd >= 0.1 && spd <= 5.0) {
            stepSizeDeg = spd;
            Serial.print(F("Glide speed set to: "));
            Serial.print(stepSizeDeg);
            Serial.println(F(" deg per step."));
          } else {
            Serial.println(F("Invalid speed! Use 0.1 to 5.0 (default 1.0)"));
          }
        }
        // Command: 'g <angle>' -> Gripper
        else if (inputString.startsWith("g ") || inputString.startsWith("G ")) {
          int gAngle = inputString.substring(2).toInt();
          gAngle = constrain(gAngle, 0, 180);
          targetServoAngle[4] = gAngle;
          Serial.print(F("Gripper moving to: "));
          Serial.print(gAngle);
          Serial.println(F(" deg"));
        }
        // Command: Numerical coordinates 'x y z [pitch]'
        else {
          float values[4];
          int count = 0;
          char buf[64];
          inputString.toCharArray(buf, sizeof(buf));
          char *token = strtok(buf, " ,");
          while (token != NULL && count < 4) {
            values[count++] = atof(token);
            token = strtok(NULL, " ,");
          }

          if (count >= 3) {
            float tx = values[0];
            float ty = values[1];
            float tz = values[2];

            // If coordinates entered are in millimeters (e.g. > 2.0), convert to meters
            if (fabs(tx) > 2.0 || fabs(ty) > 2.0 || fabs(tz) > 2.0) {
              tx /= 1000.0;
              ty /= 1000.0;
              tz /= 1000.0;
              Serial.println(F("[Auto-detected millimeters: converted to meters]"));
            }

            float solvedTheta[4];
            float solvedServos[4];
            float appliedPitch = 0.0;
            bool success = false;

            if (count == 4) {
              // 4 parameters: X, Y, Z, Pitch
              appliedPitch = values[3];
              success = solveIKFixedPitch(tx, ty, tz, appliedPitch, solvedTheta, solvedServos);
            } else {
              // 3 parameters: X, Y, Z (Auto-select pitch)
              success = solveIKAuto(tx, ty, tz, solvedTheta, solvedServos, appliedPitch);
            }

            if (success) {
              // Apply new targets
              for (int i = 0; i < 4; i++) {
                currentJointDeg[i] = solvedTheta[i];
                targetServoAngle[i] = solvedServos[i];
              }
              printResults(tx, ty, tz, appliedPitch, solvedTheta, solvedServos);
            } else {
              Serial.println(F("\n[ERROR] Target position is UNREACHABLE or exceeds servo limits!"));
              Serial.print(F("  Requested: X=")); Serial.print(tx, 3);
              Serial.print(F(" m, Y=")); Serial.print(ty, 3);
              Serial.print(F(" m, Z=")); Serial.print(tz, 3);
              if (count == 4) {
                Serial.print(F(" m, Pitch=")); Serial.print(appliedPitch, 1); Serial.println(F(" deg"));
              } else {
                Serial.println(F(" m (auto-pitch)"));
              }
              Serial.println(F("  Tip: Keep target within 0.05 m to 0.40 m radius from base."));
            }
          } else {
            Serial.println(F("Invalid command! Use 'x y z [pitch]' (e.g. '0.25 0.10 0.15 0') or 'vert'"));
          }
        }

        inputString = "";
      }
    } else {
      inputString += c;
    }
  }

  // 2. Smooth non-instantaneous motion update
  updateServosSmooth();
}
