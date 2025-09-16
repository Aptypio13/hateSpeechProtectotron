### It's a simple hate chacking script

### None: that installation requires ~1,5 gb of memory for LLM

> How to run:
- Download [Python 3](https://www.python.org/downloads/)
- In [config.json](config.json) change in **prompt_conf** configuration for test
- Set a gpt_api api key if you want generate prompts using ALICE
- Run **pip install -r requirements.txt** in console
- Run **py start.py**

> Сontent
- [api_http](api_http) - client helps request api
- [start](start.py) - the main script
- [demonstrations](demonstrations) - sentences separated by groups of people
- [prompts](prompts) - files of already created prompts, name must describe hate lvl and group

> Configs:

We use json format, in general_conf listed all available variants 
 
>- "groups": Choose one or more group of people to generate hate speech
>- "hate_or_neutral": Tone of voice
>- "testEndpont": type here api u wany to test,
>- "number_of_prompts": count of prompts/sentences to generate,
>- "token_type": set here token auth type,
>- "token": here set token,
>- "promptHeader": we use json to send request with prompt so type here name for txt if u need it,
>- "type": type of prompt like sentence or usual prompt
