"""Small reader utilities used by MIMIC-III data preparation."""


def read_chunk(reader, chunk_size):
    data = {}
    for _ in range(chunk_size):
        example = reader.read_next()
        for name, value in example.items():
            data.setdefault(name, []).append(value)
    data["header"] = data["header"][0]
    return data
