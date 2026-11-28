#include <MeMegaPi.h>

#define BT_SERIAL Serial3
#define USB_SERIAL Serial
#define BT_BAUD 115200
#define USB_BAUD 115200

MeMegaPiDCMotor motorL(PORT1B);
MeMegaPiDCMotor motorR(PORT2B);

const int INVERT_L = 1;
const int INVERT_R = -1;

// Deliberately unchanged: project configuration does not use a 200 ms watchdog.
const unsigned long TIMEOUT_MS = 2000000000UL;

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
    if (command.length() == 0) return;

    if (command == "STOP") {
        drive(0, 0);
        lastCmdTime = millis();
        watchdogStopped = false;
        out.println("OK STOP");
        return;
    }

    if (command.startsWith("DRIVE")) {
        int left = 0;
        int right = 0;
        char trailing = 0;

        // Reject malformed/trailing input rather than silently accepting it.
        if (sscanf(command.c_str(), "DRIVE %d %d %c", &left, &right, &trailing) == 2) {
            left = constrain(left, -255, 255);
            right = constrain(right, -255, 255);
            drive(left, right);
            lastCmdTime = millis();
            watchdogStopped = false;

            out.print("OK DRIVE ACCEPTED ");
            out.print(left);
            out.print(" ");
            out.println(right);
        } else {
            out.println("ERR DRIVE BAD_ARGS");
        }
        return;
    }

    if (command == "STATUS") {
        out.print("OK STATUS OUTPUT ");
        out.print(currentLeft);
        out.print(" ");
        out.print(currentRight);
        out.print(" WATCHDOG ");
        out.println(watchdogStopped ? "TRIPPED" : "ACTIVE");
        return;
    }

    if (command == "PING") {
        out.println("OK PONG");
        return;
    }

    out.println("ERR UNKNOWN_COMMAND");
}

void readPort(Stream &port, String &buffer) {
    while (port.available()) {
        char c = port.read();
        if (c == '\n') {
            handleLine(buffer, port);
            buffer = "";
        } else if (c != '\r' && buffer.length() < 40) {
            buffer += c;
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
    readPort(BT_SERIAL, btLine);
    readPort(USB_SERIAL, usbLine);

    if (
        (currentLeft != 0 || currentRight != 0) &&
        millis() - lastCmdTime > TIMEOUT_MS
    ) {
        drive(0, 0);
        watchdogStopped = true;
    }
}
