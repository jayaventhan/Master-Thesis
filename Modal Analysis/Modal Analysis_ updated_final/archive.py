import os
import json
import numpy as np

def convert_to_serializable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, complex):
        return [obj.real, obj.imag]
    return obj

def safe_float(value):
    if isinstance(value, (np.ndarray, list)):
        return [float(v) for v in value]
    return float(value)

# Create new archive and/or append clustered results to project folder archive.
# Right now, clustering is not included in algorithm. Saving stab plot data as placeholder

def archive(settings, results):
    arc_path = os.path.join('Ergebnisse', settings['pjname'], 'archive.json')
    archive_path = os.path.join(settings['datapath'], arc_path)

    # Ensure the directory exists
    os.makedirs(os.path.dirname(archive_path), exist_ok=True)

    # Load existing archive or initialize a new one
    if os.path.isfile(archive_path) and os.stat(archive_path).st_size > 0:
        with open(archive_path, 'r') as f:
            try:
                archive_data = json.load(f)
            except json.JSONDecodeError:
                print(f"Corrupted JSON file: {archive_path}. Starting fresh.")
                archive_data = {}
    else:
        archive_data = {}

    # Create or update index entry
    index_key = f"{settings['pjname']}_{settings['subname']}"
    if index_key not in archive_data:
        archive_data[index_key] = {
            'metadata': {
                'datapath': settings['datapath'],
                'pjname': settings['pjname'],
                'subname': settings['subname'],
                'filename': settings['filename']
            },
            'runs': {}
        }

    # Determine the next run number
    run_number = len(archive_data[index_key]['runs']) + 1
    run_key = f"x{run_number}"

    # Prepare data for this run
    run_data = {
        'frequency': {
            'FoundFrequencies': convert_to_serializable(results['FoundFrequencies']),
            'statistical': {
                'mean': safe_float(results['statistics']['frequency']['mean']),
                'std': safe_float(results['statistics']['frequency']['std'])
            }
        },
        'damping': {
            'FoundDampings': convert_to_serializable(results['FoundDampings']),
            'statistical': {
                'mean': safe_float(results['statistics']['damping']['mean']),
                'std': safe_float(results['statistics']['damping']['std'])
            }
        },
        'mode_shapes': {
            'FoundModeShapes': convert_to_serializable(results['FoundModeShapes'])
        },
        'timeDomain': {
            'rms': safe_float(results['statistics']['timeDomain']['rms']),
            'std': safe_float(results['statistics']['timeDomain']['std']),
            'skw': safe_float(results['statistics']['timeDomain']['skw']),
            'kurtosis': safe_float(results['statistics']['timeDomain']['kurtosis'])
        },
        'SingularValues': convert_to_serializable(results['SingularValues'])
    }

    # Handle MTN data if enabled
    if settings.get('mtn', {}).get('use') == "yes":
        run_data['mtn'] = {
            'frequency': convert_to_serializable(results.get('mtn_frequency', [])),
            'damping': convert_to_serializable(results.get('mtn_damping', [])),
            'modeshapes': convert_to_serializable(results.get('mtn_modeshapes', [])),
            'values': convert_to_serializable(results.get('mtn_values', []))
        }

    # Add this run's data to the archive
    archive_data[index_key]['runs'][run_key] = run_data

    # Save updated archive back to file
    try:
        with open(archive_path, 'w') as f:
            json.dump(archive_data, f, indent=2, default=convert_to_serializable)
        print(f"Successfully wrote to {archive_path}")
    except Exception as e:
        print(f"Error writing to file {archive_path}: {e}")

    # Update settings with the latest run number
    settings['archivename'] = run_key

    return settings
