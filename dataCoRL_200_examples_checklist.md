# DataCoRL 200 Examples Checklist

Цель: собрать 200 демонстраций для задачи с шариком, корзинкой/коробкой и сеткой 3x5.

Отмечайте галочку после успешной записи эпизода. Один пункт = один сохраненный пример.

## Обозначения

Сетка 3x5 для стартовой позиции шарика:

```text
A1 A2 A3 A4 A5
B1 B2 B3 B4 B5
C1 C2 C3 C4 C5
```

Позиция корзинки:

- `K0` = базовая позиция по центру.
- `KL` = корзинка сдвинута влево.
- `KR` = корзинка сдвинута вправо.
- `KF` = корзинка сдвинута вперед.
- `KB` = корзинка сдвинута назад.

Подставка:

- `none` = без подставки.
- `ball_high` = высокая подставка под шарик.
- `ball_long` = длинная подставка под шарик.
- `box_ball` = коробка-подставка под шарик.
- `box_basket` = коробка-подставка под корзинку.
- `box_both` = коробки-подставки под шарик и корзинку.

## Progress

- [ ] 001-075: базовый проход по сетке, корзинка в 5 позициях, без подставок.
- [ ] 076-120: шарик на высокой/длинной/коробочной подставке.
- [ ] 121-150: корзинка на коробке-подставке.
- [ ] 151-180: шарик и корзинка оба на подставках.
- [ ] 181-200: повторы сложных вариантов.

## 001-075: Сетка 3x5, Корзинка Двигается, Без Подставок

### K0, none

- [ ] 001: ball=A1, basket=K0, support=none
- [ ] 002: ball=A2, basket=K0, support=none
- [ ] 003: ball=A3, basket=K0, support=none
- [ ] 004: ball=A4, basket=K0, support=none
- [ ] 005: ball=A5, basket=K0, support=none
- [ ] 006: ball=B1, basket=K0, support=none
- [ ] 007: ball=B2, basket=K0, support=none
- [ ] 008: ball=B3, basket=K0, support=none
- [ ] 009: ball=B4, basket=K0, support=none
- [ ] 010: ball=B5, basket=K0, support=none
- [ ] 011: ball=C1, basket=K0, support=none
- [ ] 012: ball=C2, basket=K0, support=none
- [ ] 013: ball=C3, basket=K0, support=none
- [ ] 014: ball=C4, basket=K0, support=none
- [ ] 015: ball=C5, basket=K0, support=none

### KL, none

- [ ] 016: ball=A1, basket=KL, support=none
- [ ] 017: ball=A2, basket=KL, support=none
- [ ] 018: ball=A3, basket=KL, support=none
- [ ] 019: ball=A4, basket=KL, support=none
- [ ] 020: ball=A5, basket=KL, support=none
- [ ] 021: ball=B1, basket=KL, support=none
- [ ] 022: ball=B2, basket=KL, support=none
- [ ] 023: ball=B3, basket=KL, support=none
- [ ] 024: ball=B4, basket=KL, support=none
- [ ] 025: ball=B5, basket=KL, support=none
- [ ] 026: ball=C1, basket=KL, support=none
- [ ] 027: ball=C2, basket=KL, support=none
- [ ] 028: ball=C3, basket=KL, support=none
- [ ] 029: ball=C4, basket=KL, support=none
- [ ] 030: ball=C5, basket=KL, support=none

### KR, none

- [ ] 031: ball=A1, basket=KR, support=none
- [ ] 032: ball=A2, basket=KR, support=none
- [ ] 033: ball=A3, basket=KR, support=none
- [ ] 034: ball=A4, basket=KR, support=none
- [ ] 035: ball=A5, basket=KR, support=none
- [ ] 036: ball=B1, basket=KR, support=none
- [ ] 037: ball=B2, basket=KR, support=none
- [ ] 038: ball=B3, basket=KR, support=none
- [ ] 039: ball=B4, basket=KR, support=none
- [ ] 040: ball=B5, basket=KR, support=none
- [ ] 041: ball=C1, basket=KR, support=none
- [ ] 042: ball=C2, basket=KR, support=none
- [ ] 043: ball=C3, basket=KR, support=none
- [ ] 044: ball=C4, basket=KR, support=none
- [ ] 045: ball=C5, basket=KR, support=none

### KF, none

- [ ] 046: ball=A1, basket=KF, support=none
- [ ] 047: ball=A2, basket=KF, support=none
- [ ] 048: ball=A3, basket=KF, support=none
- [ ] 049: ball=A4, basket=KF, support=none
- [ ] 050: ball=A5, basket=KF, support=none
- [ ] 051: ball=B1, basket=KF, support=none
- [ ] 052: ball=B2, basket=KF, support=none
- [ ] 053: ball=B3, basket=KF, support=none
- [ ] 054: ball=B4, basket=KF, support=none
- [ ] 055: ball=B5, basket=KF, support=none
- [ ] 056: ball=C1, basket=KF, support=none
- [ ] 057: ball=C2, basket=KF, support=none
- [ ] 058: ball=C3, basket=KF, support=none
- [ ] 059: ball=C4, basket=KF, support=none
- [ ] 060: ball=C5, basket=KF, support=none

### KB, none

- [ ] 061: ball=A1, basket=KB, support=none
- [ ] 062: ball=A2, basket=KB, support=none
- [ ] 063: ball=A3, basket=KB, support=none
- [ ] 064: ball=A4, basket=KB, support=none
- [ ] 065: ball=A5, basket=KB, support=none
- [ ] 066: ball=B1, basket=KB, support=none
- [ ] 067: ball=B2, basket=KB, support=none
- [ ] 068: ball=B3, basket=KB, support=none
- [ ] 069: ball=B4, basket=KB, support=none
- [ ] 070: ball=B5, basket=KB, support=none
- [ ] 071: ball=C1, basket=KB, support=none
- [ ] 072: ball=C2, basket=KB, support=none
- [ ] 073: ball=C3, basket=KB, support=none
- [ ] 074: ball=C4, basket=KB, support=none
- [ ] 075: ball=C5, basket=KB, support=none

## 076-120: Подставки Под Шарик, Корзинка K0

### ball_high

- [ ] 076: ball=A1, basket=K0, support=ball_high
- [ ] 077: ball=A2, basket=K0, support=ball_high
- [ ] 078: ball=A3, basket=K0, support=ball_high
- [ ] 079: ball=A4, basket=K0, support=ball_high
- [ ] 080: ball=A5, basket=K0, support=ball_high
- [ ] 081: ball=B1, basket=K0, support=ball_high
- [ ] 082: ball=B2, basket=K0, support=ball_high
- [ ] 083: ball=B3, basket=K0, support=ball_high
- [ ] 084: ball=B4, basket=K0, support=ball_high
- [ ] 085: ball=B5, basket=K0, support=ball_high
- [ ] 086: ball=C1, basket=K0, support=ball_high
- [ ] 087: ball=C2, basket=K0, support=ball_high
- [ ] 088: ball=C3, basket=K0, support=ball_high
- [ ] 089: ball=C4, basket=K0, support=ball_high
- [ ] 090: ball=C5, basket=K0, support=ball_high

### ball_long

- [ ] 091: ball=A1, basket=K0, support=ball_long
- [ ] 092: ball=A2, basket=K0, support=ball_long
- [ ] 093: ball=A3, basket=K0, support=ball_long
- [ ] 094: ball=A4, basket=K0, support=ball_long
- [ ] 095: ball=A5, basket=K0, support=ball_long
- [ ] 096: ball=B1, basket=K0, support=ball_long
- [ ] 097: ball=B2, basket=K0, support=ball_long
- [ ] 098: ball=B3, basket=K0, support=ball_long
- [ ] 099: ball=B4, basket=K0, support=ball_long
- [ ] 100: ball=B5, basket=K0, support=ball_long
- [ ] 101: ball=C1, basket=K0, support=ball_long
- [ ] 102: ball=C2, basket=K0, support=ball_long
- [ ] 103: ball=C3, basket=K0, support=ball_long
- [ ] 104: ball=C4, basket=K0, support=ball_long
- [ ] 105: ball=C5, basket=K0, support=ball_long

### box_ball

- [ ] 106: ball=A1, basket=K0, support=box_ball
- [ ] 107: ball=A2, basket=K0, support=box_ball
- [ ] 108: ball=A3, basket=K0, support=box_ball
- [ ] 109: ball=A4, basket=K0, support=box_ball
- [ ] 110: ball=A5, basket=K0, support=box_ball
- [ ] 111: ball=B1, basket=K0, support=box_ball
- [ ] 112: ball=B2, basket=K0, support=box_ball
- [ ] 113: ball=B3, basket=K0, support=box_ball
- [ ] 114: ball=B4, basket=K0, support=box_ball
- [ ] 115: ball=B5, basket=K0, support=box_ball
- [ ] 116: ball=C1, basket=K0, support=box_ball
- [ ] 117: ball=C2, basket=K0, support=box_ball
- [ ] 118: ball=C3, basket=K0, support=box_ball
- [ ] 119: ball=C4, basket=K0, support=box_ball
- [ ] 120: ball=C5, basket=K0, support=box_ball

## 121-150: Корзинка На Коробке-Подставке

### K0, box_basket

- [ ] 121: ball=A1, basket=K0, support=box_basket
- [ ] 122: ball=A2, basket=K0, support=box_basket
- [ ] 123: ball=A3, basket=K0, support=box_basket
- [ ] 124: ball=A4, basket=K0, support=box_basket
- [ ] 125: ball=A5, basket=K0, support=box_basket
- [ ] 126: ball=B1, basket=K0, support=box_basket
- [ ] 127: ball=B2, basket=K0, support=box_basket
- [ ] 128: ball=B3, basket=K0, support=box_basket
- [ ] 129: ball=B4, basket=K0, support=box_basket
- [ ] 130: ball=B5, basket=K0, support=box_basket
- [ ] 131: ball=C1, basket=K0, support=box_basket
- [ ] 132: ball=C2, basket=K0, support=box_basket
- [ ] 133: ball=C3, basket=K0, support=box_basket
- [ ] 134: ball=C4, basket=K0, support=box_basket
- [ ] 135: ball=C5, basket=K0, support=box_basket

### KR, box_basket

- [ ] 136: ball=A1, basket=KR, support=box_basket
- [ ] 137: ball=A2, basket=KR, support=box_basket
- [ ] 138: ball=A3, basket=KR, support=box_basket
- [ ] 139: ball=A4, basket=KR, support=box_basket
- [ ] 140: ball=A5, basket=KR, support=box_basket
- [ ] 141: ball=B1, basket=KR, support=box_basket
- [ ] 142: ball=B2, basket=KR, support=box_basket
- [ ] 143: ball=B3, basket=KR, support=box_basket
- [ ] 144: ball=B4, basket=KR, support=box_basket
- [ ] 145: ball=B5, basket=KR, support=box_basket
- [ ] 146: ball=C1, basket=KR, support=box_basket
- [ ] 147: ball=C2, basket=KR, support=box_basket
- [ ] 148: ball=C3, basket=KR, support=box_basket
- [ ] 149: ball=C4, basket=KR, support=box_basket
- [ ] 150: ball=C5, basket=KR, support=box_basket

## 151-180: Шарик И Корзинка Оба На Подставках

### K0, box_both

- [ ] 151: ball=A1, basket=K0, support=box_both
- [ ] 152: ball=A2, basket=K0, support=box_both
- [ ] 153: ball=A3, basket=K0, support=box_both
- [ ] 154: ball=A4, basket=K0, support=box_both
- [ ] 155: ball=A5, basket=K0, support=box_both
- [ ] 156: ball=B1, basket=K0, support=box_both
- [ ] 157: ball=B2, basket=K0, support=box_both
- [ ] 158: ball=B3, basket=K0, support=box_both
- [ ] 159: ball=B4, basket=K0, support=box_both
- [ ] 160: ball=B5, basket=K0, support=box_both
- [ ] 161: ball=C1, basket=K0, support=box_both
- [ ] 162: ball=C2, basket=K0, support=box_both
- [ ] 163: ball=C3, basket=K0, support=box_both
- [ ] 164: ball=C4, basket=K0, support=box_both
- [ ] 165: ball=C5, basket=K0, support=box_both

### KL, box_both

- [ ] 166: ball=A1, basket=KL, support=box_both
- [ ] 167: ball=A2, basket=KL, support=box_both
- [ ] 168: ball=A3, basket=KL, support=box_both
- [ ] 169: ball=A4, basket=KL, support=box_both
- [ ] 170: ball=A5, basket=KL, support=box_both
- [ ] 171: ball=B1, basket=KL, support=box_both
- [ ] 172: ball=B2, basket=KL, support=box_both
- [ ] 173: ball=B3, basket=KL, support=box_both
- [ ] 174: ball=B4, basket=KL, support=box_both
- [ ] 175: ball=B5, basket=KL, support=box_both
- [ ] 176: ball=C1, basket=KL, support=box_both
- [ ] 177: ball=C2, basket=KL, support=box_both
- [ ] 178: ball=C3, basket=KL, support=box_both
- [ ] 179: ball=C4, basket=KL, support=box_both
- [ ] 180: ball=C5, basket=KL, support=box_both

## 181-200: Повторы Сложных И Краевых Вариантов

- [ ] 181: ball=A1, basket=KR, support=ball_high
- [ ] 182: ball=A5, basket=KL, support=ball_high
- [ ] 183: ball=C1, basket=KF, support=ball_high
- [ ] 184: ball=C5, basket=KB, support=ball_high
- [ ] 185: ball=B3, basket=K0, support=ball_high
- [ ] 186: ball=A1, basket=KR, support=ball_long
- [ ] 187: ball=A5, basket=KL, support=ball_long
- [ ] 188: ball=C1, basket=KF, support=ball_long
- [ ] 189: ball=C5, basket=KB, support=ball_long
- [ ] 190: ball=B3, basket=K0, support=ball_long
- [ ] 191: ball=A1, basket=KR, support=box_ball
- [ ] 192: ball=A5, basket=KL, support=box_ball
- [ ] 193: ball=C1, basket=KF, support=box_ball
- [ ] 194: ball=C5, basket=KB, support=box_ball
- [ ] 195: ball=B3, basket=K0, support=box_ball
- [ ] 196: ball=A1, basket=KR, support=box_basket
- [ ] 197: ball=A5, basket=KL, support=box_basket
- [ ] 198: ball=C1, basket=KF, support=box_both
- [ ] 199: ball=C5, basket=KB, support=box_both
- [ ] 200: ball=B3, basket=K0, support=box_both

## Notes

- Если пример сорвался, не ставьте галочку и перезапишите этот же пункт.
- Если условия слишком сложные, оставьте заметку рядом со строкой и повторите в блоке 181-200.
- Для баланса данных лучше сначала закрыть 001-180, потом добрать сложные повторы 181-200.
