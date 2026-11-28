
class RobotConversation:
    def __init__(self, agent):
        self.agent = agent
        self.running = False

    def start(self):
        """Start an interactive conversation with the robot agent."""

        self.running = True

        print("\n" + "=" * 45)
        print("AUTONOMOUS ROBOT")
        print("Local AI brain online.")
        print("Type 'exit' to quit.")
        print("Type 'reset' to start a fresh conversation.")
        print("=" * 45)

        while self.running:
            try:
                user_input = input("\nYou: ").strip()

                if not user_input:
                    continue

                command = user_input.lower()

                if command in ("exit", "quit"):
                    self.running = False
                    print("\nConversation ended.")
                    break

                if command == "reset":
                    self.agent.reset_conversation()
                    print("\nConversation history cleared.")
                    continue

                print("\nRobot: ", end="", flush=True)

                response = self.agent.run(user_input)

                print(response)

            except KeyboardInterrupt:
                self.running = False
                print("\n\nConversation interrupted.")

            except Exception as error:
                print(f"\nConversation error: {error}")

    def stop(self):
        self.running = False
