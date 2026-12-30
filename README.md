# AirCursor

AirCursor is a Windows application that allows you to control your computer using hand gestures and a standard webcam.

The application was developed as an alternative to traditional mouse input for situations where using a mouse is inconvenient, such as when your hands are dirty or you're sitting away from your desk.

**[Download AirCursor for Windows (64-bit)](https://github.com/kky1h/aircursor/releases/download/v0.1.0/AirCursor-0.1.0-windows-x64.zip)**

![AirCursor interface](docs/gestures.png)

## Installation

1. Download the latest version from [Releases](https://github.com/kky1h/aircursor/releases).
2. Extract the entire ZIP file to your preferred location.
3. Run `AirCursor.exe`.

No installation or additional software is required. All files within the AirCursor folder should remain together, including the `_internal` subfolder.

Windows may display a security warning since the application does not have a verified publisher.

## Getting started

Once opened, visit the **Info** page for a full guide on how to use AirCursor.

Select your primary hand, enable the camera, and hold your open palm facing the camera. Once recognized, the pointer will appear on your screen.

The initial position of your hand becomes the starting point for pointer movement. There is no need to align your hand with the center of the camera.

## Pointer movement

AirCursor uses a combination of relative and joystick-based movement. Small hand movements allow for precise cursor adjustments, while moving your hand farther from its starting position allows for continuous movement.

The pointer gradually changes from blue to purple as it approaches maximum speed. Moving your hand back toward its starting position reduces the speed, while a quick movement in the opposite direction stops the pointer.

Sensitivity is automatically adjusted based on the apparent size of your hand and its distance from the camera.

## Gestures

| Action | Gesture |
|---|---|
| Move | Show an open palm and move your hand. |
| Pause | Raise your index and middle fingers to form a V. |
| Click | Close your hand into a fist and release. |
| Right-click | Extend your index finger and hold until the indicator fills. |
| Drag | Make a fist over the title bar of a window and move your hand. |
| Scroll | Make a fist over a scrollable area and move your hand vertically. |
| Stop | Quickly move your hand in the opposite direction while the pointer is moving at high speed. |

## Customization

![AirCursor settings](docs/settings.png)

The Customize page allows you to adjust pointer sensitivity, smoothing, maximum speed, and hand preferences.

The primary hand is responsible for pointer movement. The secondary hand can optionally be used for clicking, dragging, and scrolling.

| Secondary hand input | Description |
|---|---|
| Off | Only the primary hand can register input. |
| Both | Either hand can register input. |
| Secondary only | The primary hand controls movement, while the secondary hand registers input. |

Additional options are available in Settings, including motion assistance, automatic lighting adjustments, pointer contrast, screen popup visibility, and startup preferences.

## Background operation

By default, closing the application window minimizes AirCursor to the system tray. If the camera is enabled, hand tracking will continue in the background and may result in unintended inputs.

This behavior can be disabled in Settings. To exit the application completely, select **Quit AirCursor** from the system tray.

## Requirements

- Windows 10 or 11 (64-bit)
- A webcam

Tracking performance and accuracy may vary depending on camera quality, lighting conditions, and available system resources.

## Privacy

The camera is disabled by default and is released when hand tracking is turned off.

Camera images are processed locally using MediaPipe. MediaPipe's privacy notice describes the usage and performance metrics sent to Google. Additional information is available in the [third-party notices](THIRD_PARTY.md).

## Running from source

AirCursor is developed using Python, OpenCV, MediaPipe, and PySide6.

Instructions for setting up the development environment, running tests, and building the portable application are available in the [build documentation](docs/build.md).

## Feedback and contact

AirCursor is currently in public beta. If you encounter any issues or have suggestions for improvements, feel free to submit an [issue](https://github.com/kky1h/aircursor/issues) or contact me directly.

When reporting an issue, please include as much detail as possible, including your Windows version, webcam model, and steps to reproduce the issue.

**Website:** [aykharutyunyan.com](https://aykharutyunyan.com/)<br>
**Email:** [hyanhayk11@gmail.com](mailto:hyanhayk11@gmail.com)

## License

AirCursor is distributed under the [MIT License](LICENSE). Third-party libraries and assets are subject to their respective [licenses](THIRD_PARTY.md).
