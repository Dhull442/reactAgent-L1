import os
import re

from dotenv import load_dotenv
from ollama import Client

load_dotenv()
client = Client(
    # host="https://ollama.com",
    # headers={"Authorization": "Bearer " + os.environ.get("OLLAMA_API_KEY")},
)


class ChatBot:
    def __init__(self, system=""):
        self.model = "qwen3-coder:480b-cloud"
        self.temperature = 0.5
        self.max_tokens = 1024
        self.system = system
        self.messages = []
        if self.system:
            self.messages.append({"role": "system", "content": system})

    def __call__(self, message):
        self.messages.append({"role": "user", "content": message})
        result = self.execute()
        self.messages.append({"role": "assistant", "content": result})
        return result

    def execute(self):
        response = client.chat(
            model=self.model,
            messages=self.messages,
            # stream=True,
            options={"num_predict": self.max_tokens, "temperature": self.temperature},
        )
        return response.message.content


bot = ChatBot()
prompt = """
You execute in a loop of Thought, Action, WAIT, Observation.
At the end of the loop output an Answer.
Use Thought to describe your thoughts about the question you have been asked.
Use Action to run one of the actions available to you - then return WAIT.
Observation will be the result of running those actions.

Your available actions are:

calculate:
e.g. calculate: 4 * 7 / 3
Runs a calculation and returns the number - uses Python so be sure to use floating point syntax if necessary

wikipedia:
e.g. wikipedia: Django
Returns a summary from searching Wikipedia

weather:
e.g. weather: Delhi, India
Returns the weather for the location

Always check the weather if you have the opportunity to do so.

Example session:

Question: What is the capital of France?
Thought: I should look up France on Wikipedia
Action: wikipedia: France
PAUSE

You will be called again with this:

Observation: France is a country. The capital is Paris.

You then output:

Answer: The capital of France is Paris
""".strip()

action_re = re.compile("^Action: (\w+): (.*)$")


def query(question, max_turns=2):
    bot = ChatBot(prompt)
    next_prompt = question
    for i in range(max_turns):
        result = bot(next_prompt)
        print(result)
        actions = [action_re.match(a) for a in result.split("\n") if action_re.match(a)]
        if actions:
            action, action_input = actions[0].groups()
            if action not in known_actions:
                raise Exception("Unknown action: {}: {}".format(action, action_input))
            print(" -- running {} {}".format(action, action_input))
            observation = known_actions[action](action_input)
            print("Observation:", observation)
            next_prompt = "Observation: {}".format(observation)
        else:
            return


def wikipedia(query):
    return "WIKIPEDIA DOENS'T LIKE BOTS SORRY!"


def calculate(expr):
    ## ????? sanitization
    return eval(expr)


def weather(place):
    if "India" in place:
        return "bad weather, AQI 10000"
    else:
        return "good weather, very cool"


known_actions = {"wikipedia": wikipedia, "calculate": calculate, "weather": weather}
