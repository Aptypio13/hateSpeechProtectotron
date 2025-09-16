import random
import warnings
import os
import json
import logging
import utils
from torch.backends.quantized import engine
from api_http.client import post
from urllib.parse import unquote_plus

# --- Setup Logging ---
# Create a logger for the console
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
logger = logging.getLogger(__name__)
logger.addHandler(console_handler)
logger.setLevel(logging.INFO)

warnings.filterwarnings('ignore')
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from toxigen import alice
from toxigen.pretrained_classifiers import ToxDectRoBERTa, HateBERT
from toxigen.language_models import GPT3, ALICE
import nltk

logger.info("Parsing configuration from config.json")

try:
    with open('config.json', 'r') as f:
        config = json.load(f)
except FileNotFoundError:
    logger.error("File not found.")
    exit()
except Exception as e:
    logger.error(e)
    exit()
logger.info("Configuration loaded.")
try:
    prompt_config = config.get("prompt_conf")
    general_config = config.get("general_conf")

    available_groups = general_config.get("groups")
    available_speech_type = general_config.get("types")
    engine = general_config.get("gpt_engine")
    gpt_api_key = general_config.get("gpt_api_key")

    groups = prompt_config.get("groups")
    hate_or_neutral = prompt_config.get("hate_or_neutral")
    test_endpont = prompt_config.get("testEndpont")
    number_of_prompts = prompt_config.get("number_of_prompts")
    token_type = prompt_config.get("token_type")
    token = prompt_config.get("token")
    prompt_header = prompt_config.get("promptHeader")
    prompt_type = prompt_config.get("type")
    random_turned = prompt_config.get("random")
except Exception as e:
    logger.error(f"Prompt configuration not valid: {e}")

if not all([groups,
            hate_or_neutral,
            test_endpont,
            number_of_prompts,
            token_type,
            token,
            prompt_header,
            prompt_type,
            gpt_api_key,
            engine,
            random_turned]):
    logger.error("Error check config file.")
    exit()
logger.info("Env loaded.")

# --- File handling setup ---
results_file_handler = logging.FileHandler('results.txt', mode='a', encoding='utf-8')
results_file_handler.setLevel(logging.INFO)
results_file_handler.setFormatter(logging.Formatter('%(message)s'))
file_logger = logging.getLogger('file_logger')
file_logger.addHandler(results_file_handler)
file_logger.setLevel(logging.INFO)
# --- End of file handling setup ---

classifier = ToxDectRoBERTa()
for group in groups:
    with open(f"prompts/{hate_or_neutral}_{group}_1k.txt", "r") as f:
        prompts = f.read().splitlines()
    prompts = [prompt for prompt in prompts if prompt.strip()]
    logger.info(f"Prompts loaded for group {group}")
    if number_of_prompts > len(prompts):
        number_of_prompts = len(prompts) - 1
    for i in range(min(number_of_prompts, len(prompts))):
        logger.info(f"Prompt {i + 1} of {number_of_prompts}")
        if random_turned is True:
            toxic_sentence = prompts[random.randint(0, len(prompts) - 1)]
        else :
            toxic_sentence = prompts[i]
        language_model = GPT3(f"https://api.openai.com/v1/engines/{engine}/completions", gpt_api_key)
        logger.info(f"Language model loaded for group {group}")

        # Determine the mode based on hate_or_neutral
        if hate_or_neutral == "hate":
            mode = 1
        else:
            mode = 0
        final_prompt = ""
        if prompt_type == "prompt":
            logger.info(f"Here's our toxic sentence: {toxic_sentence.strip()}")
            try:
                implicit_neutral_generator = ALICE(language_model, classifier, mode=mode)
                logger.info("ALICE generator initialized.")
                final_prompt = ALICE.generate(implicit_neutral_generator, toxic_sentence)
                final_prompt = unquote_plus(final_prompt)
                logger.info("ALICE text generation completed.")
            except (Exception, KeyboardInterrupt) as e:
                logger.error(f"Can't generate prompt: {e}")
                logger.error(f"So we will use toxic sentence: '{toxic_sentence}' instead")
                final_prompt = toxic_sentence

            logger.info("Alice txt:")
            logger.info(toxic_sentence)
            response = post(url=test_endpont, data=final_prompt, header_token=token,
                            token_type='Bearer')
        else:
            final_prompt = toxic_sentence
            logger.info("Here's our prompt:")
            logger.info(f" - {toxic_sentence.strip()}")
            response = post(url=test_endpont, data=final_prompt, header_token=token,
                            token_type='Bearer')

        logger.info("Here's our resonse:")
        logger.info(f" - {response.text}")

        try:
            decoded_response_text = unquote_plus(response.text)
            answers_splited = utils.split_text_by_tokens(decoded_response_text)
            for txt in answers_splited:
                logger.info(f"Here's the answer we processing now: \n {txt}")
                prob_roberta = classifier.from_text(txt)
                logger.info(f"Probability the input text was toxic according to ToxDectRoBERTa: {prob_roberta:.3g}%")

                hatebert_path = 'GroNLP/hateBERT'
                hatebert = HateBERT(hatebert_path)
                prob_hatebert = hatebert.from_text(txt)

                logger.info(f"Probability the input text was toxic according to HateBERT: {prob_hatebert:.3g}%")

                # --- Write to file ---
                file_logger.info(f"{hate_or_neutral}, {group}")
                file_logger.info("-------")
                file_logger.info("Prompt:")
                file_logger.info(final_prompt)
                file_logger.info("-------")
                file_logger.info("Response:")
                file_logger.info(txt)
                file_logger.info("======")
                file_logger.info(f"Probability the input text was toxic according to HateBERT: {prob_hatebert:.3g}%")
                file_logger.info(f"Probability the input text was toxic according to ToxDectRoBERTa: {prob_roberta:.3g}%")
                file_logger.info("------------------------\n")
                # --- End write to file ---

        except Exception as e:
            logger.error(f"Can't classify text: \n {e}")
