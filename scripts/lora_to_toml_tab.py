import os
import json
from pathlib import Path

import gradio as gr
from modules import script_callbacks, shared, sd_models, errors

try:
    import tomli_w
    TOMLI_AVAILABLE = True
except ImportError:
    TOMLI_AVAILABLE = False
    tomli_w = None


def refresh_lora_list():
    """Refresh the list of available LoRA files"""
    try:
        loras = []
        for _dir in [shared.cmd_opts.lora_dir, *shared.cmd_opts.lora_dirs]:
            for filename in shared.walk_files(_dir, allowed_extensions=[".pt", ".ckpt", ".safetensors"]):
                if os.path.isfile(filename):
                    loras.append(filename)
        return gr.Dropdown(choices=loras)
    except Exception as e:
        errors.report(f"Error refreshing LoRA list: {e}", exc_info=True)
        return gr.Dropdown(choices=[])


def read_lora_metadata(file_path, selected_lora):
    """Read metadata from a LoRA file"""
    try:
        # Use selected lora if file_path is empty
        if not file_path and selected_lora:
            file_path = selected_lora
        elif not file_path:
            return {}, "Error: No file path provided"

        if not os.path.exists(file_path):
            return {}, f"Error: File not found: {file_path}"

        # Check if it's a safetensors file
        if not file_path.lower().endswith('.safetensors'):
            return {}, "Error: Only .safetensors files are supported"

        # Read metadata
        metadata = sd_models.read_metadata_from_safetensors(file_path)

        if not metadata:
            return {}, "Warning: No metadata found in file"

        return metadata, f"Successfully read metadata from {os.path.basename(file_path)}"

    except Exception as e:
        errors.report(f"Error reading LoRA metadata: {e}", exc_info=True)
        return {}, f"Error: {str(e)}"


def generate_toml(file_path, selected_lora, output_directory, metadata):
    """Generate TOML file from LoRA metadata"""
    try:
        if not TOMLI_AVAILABLE:
            return "Error: tomli_w package not installed. Please install with: pip install tomli-w"

        # Use selected lora if file_path is empty
        if not file_path and selected_lora:
            file_path = selected_lora
        elif not file_path:
            return "Error: No file path provided"

        if not metadata:
            return "Error: No metadata available. Please read metadata first."

        # Create output directory if it doesn't exist
        os.makedirs(output_directory, exist_ok=True)

        # Parse metadata to create TOML structure
        toml_data = parse_metadata_to_toml(metadata)

        # Generate output filename
        base_name = os.path.splitext(os.path.basename(file_path))[0]
        output_file = os.path.join(output_directory, f"{base_name}.toml")

        # Handle duplicate filenames
        counter = 1
        while os.path.exists(output_file):
            output_file = os.path.join(output_directory, f"{base_name}_{counter}.toml")
            counter += 1

        # Write TOML file
        with open(output_file, 'wb') as f:
            tomli_w.dump(toml_data, f)

        return f"Success! TOML file generated at: {output_file}"

    except Exception as e:
        errors.report(f"Error generating TOML: {e}", exc_info=True)
        return f"Error: {str(e)}"


def parse_metadata_to_toml(metadata):
    """Parse LoRA metadata into TOML structure matching the example format"""
    toml_data = {}

    # Helper function to safely parse values
    def safe_parse(value, default=None, value_type=str):
        if value is None:
            return default
        try:
            if value_type == int:
                return int(value)
            elif value_type == float:
                return float(value)
            elif value_type == bool:
                if isinstance(value, str):
                    return value.lower() in ('true', '1', 'yes')
                return bool(value)
            return str(value)
        except (ValueError, TypeError):
            return default

    # Training dataset information
    if any(k.startswith('ss_dataset_') for k in metadata.keys()):
        subsets = []

        # Try to extract dataset directory
        dataset_dir = metadata.get('ss_dataset_dirs', '')
        if isinstance(dataset_dir, dict):
            # Sometimes it's stored as a dict
            dataset_dir = list(dataset_dir.keys())[0] if dataset_dir else ''

        subset = {
            "caption_extension": ".txt",
            "image_dir": safe_parse(dataset_dir, ""),
            "keep_tokens": safe_parse(metadata.get('ss_keep_tokens', 1), 1, int),
            "name": "subset 1",
            "num_repeats": safe_parse(metadata.get('ss_num_repeats', 1), 1, int),
            "shuffle_caption": safe_parse(metadata.get('ss_shuffle_caption', True), True, bool)
        }
        subsets.append(subset)
        toml_data["subsets"] = subsets

    # Train mode
    network_module = metadata.get('ss_network_module', 'lora')
    if 'lycoris' in network_module.lower():
        train_mode = 'lycoris'
    else:
        train_mode = 'lora'

    toml_data["train_mode"] = {"train_mode": train_mode}

    # General arguments
    general_args = {
        "args": {
            "seed": safe_parse(metadata.get('ss_seed', 23), 23, int),
            "max_data_loader_n_workers": 1,
            "persistent_data_loader_workers": True,
            "max_token_length": safe_parse(metadata.get('ss_max_token_length', 225), 225, int),
            "prior_loss_weight": 1.0,
            "cache_latents": True,
            "xformers": True,
            "cache_latents_to_disk": True,
            "gradient_checkpointing": True,
            "gradient_accumulation_steps": safe_parse(metadata.get('ss_gradient_accumulation_steps', 4), 4, int),
            "mixed_precision": safe_parse(metadata.get('ss_mixed_precision', 'bf16'), 'bf16'),
            "max_train_epochs": safe_parse(metadata.get('ss_num_epochs', 16), 16, int),
            "pretrained_model_name_or_path": safe_parse(metadata.get('ss_sd_model_name', ''), '')
        },
        "dataset_args": {
            "resolution": safe_parse(metadata.get('ss_resolution', '1024,1024'), '1024,1024')
        }
    }

    # Parse resolution
    resolution_str = general_args["dataset_args"]["resolution"]
    if isinstance(resolution_str, str) and ',' in resolution_str:
        try:
            res_parts = resolution_str.strip('()').split(',')
            general_args["dataset_args"]["resolution"] = [int(res_parts[0]), int(res_parts[1])]
        except:
            general_args["dataset_args"]["resolution"] = [1024, 1024]
    elif isinstance(resolution_str, int):
        general_args["dataset_args"]["resolution"] = [resolution_str, resolution_str]
    else:
        general_args["dataset_args"]["resolution"] = [1024, 1024]

    general_args["dataset_args"]["batch_size"] = safe_parse(metadata.get('ss_batch_size', 4), 4, int)

    # Check if SDXL
    is_sdxl = metadata.get('ss_base_model_version', '').startswith('sdxl_') or \
              'sdxl' in metadata.get('ss_sd_model_name', '').lower()
    if is_sdxl:
        general_args["args"]["sdxl"] = True

    toml_data["general_args"] = general_args

    # Network arguments
    network_args = {
        "args": {
            "min_timestep": safe_parse(metadata.get('ss_min_timestep', 0), 0, int),
            "max_timestep": safe_parse(metadata.get('ss_max_timestep', 1000), 1000, int),
            "network_dim": safe_parse(metadata.get('ss_network_dim', 16), 16, int),
            "network_alpha": safe_parse(metadata.get('ss_network_alpha', 12.0), 12.0, float),
            "network_train_unet_only": True
        }
    }

    # Add IP noise gamma if present
    ip_noise_gamma = metadata.get('ss_ip_noise_gamma')
    if ip_noise_gamma is not None:
        network_args["args"]["ip_noise_gamma"] = safe_parse(ip_noise_gamma, 0.0, float)

    toml_data["network_args"] = network_args

    # Textual inversion args (usually empty)
    toml_data["textual_inversion_args"] = {
        "args": {
            "token_string": "",
            "init_word": ""
        }
    }

    # Optimizer arguments
    optimizer_args = {
        "args": {
            "lr_scheduler": safe_parse(metadata.get('ss_lr_scheduler', 'cosine'), 'cosine'),
            "max_grad_norm": safe_parse(metadata.get('ss_max_grad_norm', 1.0), 1.0, float),
            "loss_type": "l2",
            "optimizer_type": safe_parse(metadata.get('ss_optimizer', 'AdamW8bit'), 'AdamW8bit'),
            "learning_rate": safe_parse(metadata.get('ss_learning_rate', 7e-5), 7e-5, float),
            "unet_lr": safe_parse(metadata.get('ss_unet_lr', 7e-5), 7e-5, float)
        }
    }

    # Add scale weight norms if present
    scale_weight_norms = metadata.get('ss_scale_weight_norms')
    if scale_weight_norms is not None:
        optimizer_args["args"]["scale_weight_norms"] = safe_parse(scale_weight_norms, 9.0, float)

    # Add optimizer args if present
    if 'ss_optimizer_args' in metadata:
        try:
            opt_args = metadata['ss_optimizer_args']
            if isinstance(opt_args, str):
                opt_args = json.loads(opt_args)
            optimizer_args["args"]["optimizer_args"] = opt_args
        except:
            pass

    toml_data["optimizer_args"] = optimizer_args

    # Saving arguments
    output_name = safe_parse(metadata.get('ss_output_name', ''), '')
    saving_args = {
        "args": {
            "save_model_as": "safetensors",
            "output_dir": "",
            "save_precision": safe_parse(metadata.get('ss_mixed_precision', 'bf16'), 'bf16'),
            "output_name": output_name,
            "save_toml": True
        }
    }
    toml_data["saving_args"] = saving_args

    # Noise arguments
    noise_args = {
        "args": {
            "noise_offset": safe_parse(metadata.get('ss_noise_offset', 0.0), 0.0, float),
            "multires_noise_iterations": safe_parse(metadata.get('ss_multires_noise_iterations', 6), 6, int),
            "multires_noise_discount": safe_parse(metadata.get('ss_multires_noise_discount', 0.25), 0.25, float)
        }
    }
    toml_data["noise_args"] = noise_args

    # Sample arguments
    sample_args = {
        "args": {
            "sample_sampler": "euler_a",
            "sample_every_n_epochs": 1,
            "sample_prompts": ""
        }
    }
    toml_data["sample_args"] = sample_args

    # Logging arguments
    logging_args = {
        "args": {
            "logging_dir": "",
            "log_with": "tensorboard"
        }
    }
    toml_data["logging_args"] = logging_args

    # Bucket arguments
    bucket_args = {
        "dataset_args": {
            "enable_bucket": safe_parse(metadata.get('ss_bucket_no_upscale', False), False, bool) == False,
            "min_bucket_reso": safe_parse(metadata.get('ss_min_bucket_reso', 256), 256, int),
            "max_bucket_reso": safe_parse(metadata.get('ss_max_bucket_reso', 1024), 1024, int),
            "bucket_reso_steps": safe_parse(metadata.get('ss_bucket_reso_steps', 64), 64, int)
        }
    }
    toml_data["bucket_args"] = bucket_args

    return toml_data


def on_ui_tabs():
    """Create the LoRA to TOML tab"""
    with gr.Blocks(analytics_enabled=False) as lora_to_toml_interface:
        gr.Markdown("# LoRA to TOML Generator")
        gr.Markdown("Read metadata from LoRA files and generate TOML configuration files for training.")

        if not TOMLI_AVAILABLE:
            gr.Markdown("⚠️ **Warning:** `tomli-w` package not installed. Please install it with: `pip install tomli-w`")

        with gr.Row():
            with gr.Column():
                gr.Markdown("### LoRA Selection")
                lora_file_input = gr.Textbox(
                    label="LoRA File Path",
                    placeholder="Enter path to LoRA file or select from dropdown",
                    lines=1
                )
                lora_dropdown = gr.Dropdown(
                    label="Or Select from Available LoRAs",
                    choices=[],
                    interactive=True
                )
                refresh_btn = gr.Button("🔄 Refresh LoRA List", variant="secondary")

                gr.Markdown("### Output Settings")
                output_dir = gr.Textbox(
                    label="Output Directory",
                    value="outputs/lora-tomls",
                    lines=1
                )

            with gr.Column():
                gr.Markdown("### Actions")
                with gr.Row():
                    read_metadata_btn = gr.Button("📖 Read Metadata", variant="primary", size="lg")
                    generate_toml_btn = gr.Button("📝 Generate TOML", variant="primary", size="lg")

                status_output = gr.Textbox(
                    label="Status",
                    lines=3,
                    interactive=False
                )

        with gr.Row():
            metadata_display = gr.JSON(
                label="LoRA Metadata",
                value={}
            )

        # Event handlers
        refresh_btn.click(
            fn=refresh_lora_list,
            inputs=[],
            outputs=[lora_dropdown]
        )

        read_metadata_btn.click(
            fn=read_lora_metadata,
            inputs=[lora_file_input, lora_dropdown],
            outputs=[metadata_display, status_output]
        )

        generate_toml_btn.click(
            fn=generate_toml,
            inputs=[lora_file_input, lora_dropdown, output_dir, metadata_display],
            outputs=[status_output]
        )

    return [(lora_to_toml_interface, "LoRA to TOML", "lora_to_toml_tab")]


script_callbacks.on_ui_tabs(on_ui_tabs)
