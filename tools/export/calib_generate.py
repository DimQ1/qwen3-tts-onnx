"""Sampled PyTorch generations (non-streaming text) in the ref_*.json format, as calibration / held-out data for
weight quantization (GPTQ Hessians, bias correction, low-rank fixes) and for quant_eval.py.

Sampling uses the runtime defaults (temperature 0.9, top-k 50, repetition penalty 1.05), so the code predictor
and the talker see the same distribution of inputs as in the app. Texts differ from the Parakeet gate set.

  python calib_generate.py --model hf/Qwen3-TTS-12Hz-0.6B-CustomVoice --out results/calib
"""
import argparse, json, os, time
import torch

from qwen_tts import Qwen3TTSModel

# (key, language, speaker, text); "cal_*" for calibration, "val_*" held out for evaluation
CASES = [
    ("cal_en1", "english", "ryan", "The library opens at nine, but the reading room stays closed until noon on Sundays."),
    ("cal_en2", "english", "serena", "Could you please send me the final numbers before tomorrow's meeting? Thanks a lot!"),
    ("cal_en3", "english", "ryan", "Wow, that was close! The train left exactly thirty seconds after we jumped on."),
    ("cal_en4", "english", "serena", "In nineteen sixty-nine, two astronauts walked on the Moon while millions watched."),
    ("cal_ru1", "russian", "ryan", "Библиотека открывается в девять, но читальный зал по воскресеньям закрыт до полудня."),
    ("cal_ru2", "russian", "serena", "Пожалуйста, пришлите мне итоговые цифры до завтрашней встречи. Большое спасибо!"),
    ("cal_ru3", "russian", "ryan", "Ого, вот это было близко! Поезд ушёл ровно через тридцать секунд после нас."),
    ("cal_ru4", "russian", "serena", "Осенью в лесу пахнет грибами, мокрой листвой и немного дымом от костра."),
    # longer ones: the talker sees one token per frame, so its Hessians need many frames
    ("cal_en5", "english", "ryan", "When the storm finally passed, the whole village came out to look at the river. It had risen almost to the bridge, carrying branches, boards and even a small wooden boat."),
    ("cal_en6", "english", "serena", "Please remember that the office will be closed on Friday. If you need anything urgently, call the support line, and someone will get back to you within two hours."),
    ("cal_en7", "english", "ryan", "I tried three different recipes for bread this month. The first one was too dry, the second one never rose, but the third one was honestly perfect."),
    ("cal_en8", "english", "serena", "Scientists believe that the oldest trees on Earth are more than four thousand years old. Some of them still grow in the mountains of California."),
    ("cal_en9", "english", "ryan", "Are you sure about that? I checked the schedule twice this morning, and the last bus leaves at eleven forty, not at midnight."),
    ("cal_en10", "english", "serena", "Our new app lets you track expenses, set monthly goals, and share a budget with your family. Download it today and get three months for free."),
    ("cal_ru5", "russian", "ryan", "Когда буря наконец утихла, вся деревня вышла посмотреть на реку. Она поднялась почти до моста и несла ветки, доски и даже маленькую деревянную лодку."),
    ("cal_ru6", "russian", "serena", "Напоминаем, что в пятницу офис не работает. Если вам что-то срочно понадобится, позвоните в службу поддержки, и вам ответят в течение двух часов."),
    ("cal_ru7", "russian", "ryan", "В этом месяце я попробовал три разных рецепта хлеба. Первый получился слишком сухим, второй так и не поднялся, а третий, честно говоря, был идеальным."),
    ("cal_ru8", "russian", "serena", "Учёные считают, что самым старым деревьям на Земле больше четырёх тысяч лет. Некоторые из них до сих пор растут в горах Калифорнии."),
    ("cal_ru9", "russian", "ryan", "Ты уверен? Я дважды проверял расписание сегодня утром, и последний автобус уходит в двадцать три сорок, а не в полночь."),
    ("cal_ru10", "russian", "serena", "Наше новое приложение помогает учитывать расходы, ставить цели на месяц и вести общий бюджет с семьёй. Скачайте его сегодня и получите три месяца бесплатно."),
    ("val_en1", "english", "ryan", "Honestly, I did not expect the weather to change so quickly this afternoon."),
    ("val_en2", "english", "serena", "Turn left at the second traffic light, then keep going straight for about a mile."),
    ("val_ru1", "russian", "ryan", "Честно говоря, я не ожидал, что погода так быстро изменится сегодня днём."),
    ("val_ru2", "russian", "serena", "На втором светофоре поверните налево и дальше езжайте прямо около километра."),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=400)
    ap.add_argument("--only", nargs="*", help="keys to generate (default: all missing)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tts = Qwen3TTSModel.from_pretrained(a.model, device_map="cpu", dtype=torch.float32, attn_implementation="eager")
    model = tts.model
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    for i, (key, lang, spk, text) in enumerate(CASES):
        path = os.path.join(a.out, f"{key}.json")
        if (a.only and key not in a.only) or (not a.only and os.path.exists(path)):
            continue
        torch.manual_seed(1234 + i)
        ids = tts._tokenize_texts([tts._build_assistant_text(text)])
        t0 = time.time()
        with torch.no_grad():
            codes_list, _ = model.generate(
                input_ids=ids, languages=[lang], speakers=[spk], non_streaming_mode=True,
                max_new_tokens=a.max_new_tokens, do_sample=True, top_k=50, top_p=1.0, temperature=0.9,
                subtalker_dosample=True, subtalker_top_k=50, subtalker_top_p=1.0, subtalker_temperature=0.9,
                repetition_penalty=1.05)
        codes = codes_list[0]
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"text": text, "language": lang, "speaker": spk, "streaming_text": False,
                       "input_ids": ids[0][0].tolist(), "codes": codes.tolist(), "gen_seconds": time.time() - t0,
                       "audio_seconds": codes.shape[0] / 12.5}, f, ensure_ascii=False)
        print(f"{key}: frames={codes.shape[0]} gen={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
