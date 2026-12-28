"""What WingMan says when time is up.

These lines are ready-made, so they cost nothing: by the time they are used,
WingMan has stopped transcribing and stopped asking Claude.
"""

import random

OUT_OF_TIME = [
    "Hey now, you don't have to clean out all of Sameer's credits!",
    "I think I'm getting a little sleepy. We can talk again tomorrow!",
    "Okay, my social battery is officially at zero. Catch me tomorrow!",
    "Sameer just looked at the bill and made a face. Let's pick this up tomorrow!",
    "Ooh, that's my bedtime. Yes, stick figures have bedtimes!",
    "You've used up all your minutes, and honestly? Worth it. See you tomorrow!",
    "I'd love to keep going, but I'm basically running on pocket change here. Tomorrow?",
    "My arms are literally sticks, and even they're tired. Let's talk tomorrow!",
]

STILL_TALKING = [
    "Zzz... huh? Oh, you're still here! Tomorrow, I promise!",
    "I can hear a voice, but I'm off the clock!",
    "Nice try! Sameer's wallet says no.",
    "Shh, I'm sleeping. You can tell, because my eyes are... well, they're always open.",
    "La la la, can't hear you! Seriously, I can't. Come back tomorrow!",
    "Whatever that was, I bet it was great. Save it for tomorrow!",
]

TAKE_A_BREAK = [
    "Whoa, that's five minutes already! Hit start if you're not done with me.",
    "Quick stretch break! I need to shake out my stick legs. Hit start to keep going!",
    "Okay, hold that thought! Five minutes is my limit per call, so just call me right back.",
]

EVERYONE_OUT = [
    "Wow, I'm popular today! I've talked myself hoarse, so come back tomorrow!",
    "So many people came by today that Sameer had to cut me off. Try me tomorrow!",
]

pick = random.choice
