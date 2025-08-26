SYMBOLS = set(r"!@#$%^&*()-_=+[]{};:'\",.<>/?\|`~ ")

def classes_flags(s: str):
    has_l = any(c.islower() for c in s)
    has_u = any(c.isupper() for c in s)
    has_d = any(c.isdigit() for c in s)
    has_s = any(c in SYMBOLS for c in s)
    return has_l, has_u, has_d, has_s


def main():

