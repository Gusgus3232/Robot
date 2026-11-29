import queue
import threading


class RobotConversation:
    def __init__(self, agent, voice_input=None):
        self.agent = agent
        self.voice_input = voice_input
        self.running = False
        self._input_queue = queue.Queue()
        self._input_thread = None

    def _read_console(self):
        """Keep typed input available while voice recognition runs."""
        while self.running:
            try:
                value = input("\nYou (type): ").strip()
            except (EOFError, KeyboardInterrupt):
                self._input_queue.put(("exit", ""))
                return
            if value:
                self._input_queue.put(("typed", value))

    def start(self):
        """Run typed and wake-word voice input through the same agent."""
        self.running = True

        print("\n" + "=" * 45)
        print("AUTONOMOUS ROBOT")
        print("Local AI brain online.")
        print("Say 'hey robot' followed by a command, or type normally.")
        print("Type 'exit' to quit; type 'reset' to clear conversation.")
        print("=" * 45)

        if self.voice_input:
            self.voice_input.start(
                on_command=lambda text: self._input_queue.put(("voice", text))
            )

        self._input_thread = threading.Thread(
            target=self._read_console,
            name="robot-console-input",
            daemon=True,
        )
        self._input_thread.start()

        try:
            while self.running:
                try:
                    source, user_input = self._input_queue.get()
                    if source == "exit":
                        self.running = False
                        print("\nConversation ended.")
                        break
                    if not user_input:
                        continue

                    command = user_input.lower().strip()
                    if command in ("exit", "quit"):
                        self.running = False
                        print("\nConversation ended.")
                        break
                    if command == "reset":
                        self.agent.reset_conversation()
                        print("\nConversation history cleared.")
                        continue

                    label = "Voice" if source == "voice" else "You"
                    print(f"\n{label}: {user_input}")
                    print("\nRobot: ", end="", flush=True)
                    try:
                        response = self.agent.run(user_input)
                        print(response)
                    except Exception as error:
                        print(f"\nConversation error: {error}")
                except KeyboardInterrupt:
                    self.running = False
                    print("\n\nConversation interrupted.")
        finally:
            self.running = False
            if self.voice_input:
                self.voice_input.stop()

    def stop(self):
        self.running = False
        if self.voice_input:
            self.voice_input.stop()
