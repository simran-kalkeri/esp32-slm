idf_component_register(
    SRCS
        "main.c"
        "int4_ops.c"
        "bert_inference.c"
        "tokenizer.c"
    INCLUDE_DIRS
        "."
    EMBED_FILES
        # Place bert_tiny_int4.bin in main/ after downloading from Colab
        # Uncomment the line below once you have the binary:
        # "bert_tiny_int4.bin"
)
