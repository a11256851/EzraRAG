from experiments.exps.exp1 import Exp1

if __name__ == "__main__":
    exp_list = [Exp1()]

    for idx, exp in enumerate(exp_list, start=1):
        print(f"[{idx}] ", end="")
        exp.showInfo()

    choose = input("[A]ll, [\\d]th: ").strip()

    if choose.upper() == "A":
        for exp in exp_list:
            exp.eval()
    elif choose.isdigit():
        index = int(choose) - 1
        if 0 <= index < len(exp_list):
            exp_list[index].eval()
        else:
            print(f"Choose between 1 ~ {len(exp_list)}")
