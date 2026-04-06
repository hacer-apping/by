# telegram_bot.py

import logging
from telegram import Update
from telegram.ext import Updater, CommandHandler, MessageHandler, Filters, CallbackContext
from transformers import AutoModelForCausalLM, AutoTokenizer

# تهيئة نموذج وتوكنير الذكاء الاصطناعي
model_name = "distilgpt2"  # يمكنك استبدال هذا بالموديل الذي تختاره
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# تهيئة تسجيل الدخول
logging.basicConfig(format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', level=logging.INFO)
logger = logging.getLogger(__name__)

def start(update: Update, context: CallbackContext) -> None:
    """أرسل رسالة ترحيب عند تلقي /start."""
    update.message.reply_text('مرحبا بك في البوت المحرف! اكتب رسالة وسأحاول الرد بطريقة منحرفة.')

def reply(update: Update, context: CallbackContext) -> None:
    """رد على الرسالة وفقاً للذكاء الاصطناعي."""
    user_message = update.message.text
    input_ids = tokenizer.encode(user_message + tokenizer.eos_token, return_tensors='pt')
    output = model.generate(input_ids, max_length=1000, do_sample=True, top_p=0.95, top_k=50)
    reply_message = tokenizer.decode(output[0], skip_special_tokens=True)
    update.message.reply_text(reply_message)

def main() -> None:
    """بداية بوت تيليجرام."""
    # تعيين الـ Token الخاص ببوت تيليجرام
    updater = Updater("8610953438:AAHmFX_JITFpMJhV306OIUKVdzO68wcCczE", use_context=True)

    dispatcher = updater.dispatcher

    dispatcher.add_handler(CommandHandler("start", start))
    dispatcher.add_handler(MessageHandler(Filters.text & ~Filters.command, reply))

    updater.start_polling()
    updater.idle()

if __name__ == '__main__':
    main()
