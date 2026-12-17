#!/bin/bash

# Configuration
SOURCE_DIR="."                 # Where your .py files live
DEST_DIR="notebooks"           # Current folder (or change to 'notebooks')

echo "Converting .py files from '$SOURCE_DIR' to notebooks in '$DEST_DIR'..."

# Create destination directory if it doesn't exist (optional)
mkdir -p "$DEST_DIR"

# Loop through all python files in the source directory
for py_file in "$SOURCE_DIR"/*.py; do
    filename=$(basename -- "$py_file")
    name="${filename%.*}"
    
    # define output path
    ipynb_file="$DEST_DIR/$name.ipynb"

    echo "----------- Converting $filename to $name.ipynb"
    
    # Convert using jupytext
    jupytext --to notebook "$py_file" -o "$ipynb_file"
done

echo "Conversion complete!"
