## Dataset structure:

The following folder structure must be respected:
```bash
    args.data_path/
    ├── train/
    │   ├── metadata.json
    │   └── img
    │       │── foo.png
    │       │── bar.png
    │       └── ...
    └── validation/
        ├── metadata.json
        └── img
            │── 3.png
            │── xy.png
            └── ...
 ```
 
 The metadata.json contains all the labels for the files in the img folder.
It follows the structure: ```{"image1_file_name":{"key1": "value", "key2": "value", ...}}```
