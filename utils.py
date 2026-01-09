def load_class_txt(class_txt_path):
    class_names = []
    with open(class_txt_path, "r", encoding="utf-8") as f:
        for line in f:
            name = line.strip()
            if name:
                class_names.append(name)
    return class_names
