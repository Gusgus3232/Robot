
#include <MeMegaPi.h>

// Bluetooth and USB serial connections
#define BT_SERIAL Serial3
#define USB_SERIAL Serial

#define BT_BAUD 115200
#define USB_BAUD 115200

// Motor connections
MeMegaPiDCMotor motorL(PORT1B);
MeMegaPiDCMotor motorR(PORT2B);

// Reverse signs if a motor is mounted in the opposite orientation
const int INVERT_L = 1;
const int INVERT_R = -1;

// Stop motors if communication is lost
const unsigned long TIMEOUT_MS = 2000000000;

unsigned long lastCmdTime = 0;

int currentLeft = 0;
int currentRight = 0;

bool watchdogStopped = false;

String btLine = "";
String usbLine = "";


void drive(int left, int right) {
    left = constrain(left, -255, 255);
    right = constrain(right, -255, 255);

    currentLeft = left;
    currentRight = right;

    motorL.run(left * INVERT_L);
    motorR.run(right * INVERT_R);
}


void handleLine(String command, Stream &out) {
    command.trim();
    command.toUpperCase();

    if (command.length() == 0) {
        return;
    }

    // Stop motors immediately
    if (command == "STOP") {
        drive(0, 0);

        lastCmdTime = millis();
        watchdogStopped = false;

        out.println("OK STOP");
        return;
    }

    // Set continuous motor output
    if (command.startsWith("DRIVE")) {
        int left = 0;
        int right = 0;

        if (sscanf(command.c_str(), "DRIVE %d %d", &left, &right) == 2) {
            left = constrain(left, -255, 255);
            right = constrain(right, -255, 255);

            drive(left, right);

            lastCmdTime = millis();
            watchdogStopped = false;

            out.print("OK DRIVE ");
            out.print(left);
            out.print(" ");
            out.println(right);
        } else {
            out.println("ERR BAD_ARGS");
        }

        return;
    }

    // Report current controller state
    if (command == "STATUS") {
        out.print("OK STATUS ");
        out.print(currentLeft);
        out.print(" ");
        out.print(currentRight);
        out.print(" WATCHDOG ");

        out.println(watchdogStopped ? "TRIPPED" : "ACTIVE");
        return;
    }

    out.println("ERR UNKNOWN");
}


void readPort(Stream &port, String &buffer) {
    while (port.available()) {
        char c = port.read();

        if (c == '\n') {
            handleLine(buffer, port);
            buffer = "";
        }
        else if (c != '\r') {
            if (buffer.length() < 40) {
                buffer += c;
            }
        }
    }
}


void setup() {
    USB_SERIAL.begin(USB_BAUD);
    BT_SERIAL.begin(BT_BAUD);

    drive(0, 0);

    lastCmdTime = millis();

    USB_SERIAL.println("READY");
    BT_SERIAL.println("READY");
}


void loop() {
    // Listen to both connections
    readPort(BT_SERIAL, btLine);
    readPort(USB_SERIAL, usbLine);

    // Communication watchdog
    if (
        (currentLeft != 0 || currentRight != 0) &&
        millis() - lastCmdTime > TIMEOUT_MS
    ) {
        drive(0, 0);
        watchdogStopped = true;
    }
}
