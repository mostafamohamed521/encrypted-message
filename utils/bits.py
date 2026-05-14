DELIMITER_BITS = 16


def text_to_bits(text):
    bits = []
    for char in text:
        bits += [int(b) for b in format(ord(char), '08b')]
    bits += [0] * DELIMITER_BITS
    return bits


def bits_to_text(bits):
    chars = []
    for i in range(0, len(bits) - 8, 8):
        code = int(''.join(map(str, bits[i:i + 8])), 2)
        if code == 0:
            break
        chars.append(chr(code))
    return ''.join(chars)
