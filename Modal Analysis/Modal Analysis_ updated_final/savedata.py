import os
import pickle

def savedata(settings, logs, data, results):
    projectname = settings['pjname']

    # Check if result folder exists
    if not os.path.exists('Ergebnisse'):
        os.mkdir('Ergebnisse')

    # Check if project folder exists
    project_folder = os.path.join('Ergebnisse', projectname)
    if not os.path.exists(project_folder):
        os.mkdir(project_folder)

    # Check if subname folder exists
    subname_folder = os.path.join(project_folder, settings['subname'])
    if not os.path.exists(subname_folder):
        os.mkdir(subname_folder)

    # Create the filename directory
    filename_folder = os.path.join(subname_folder, settings['filename'])

    # Use os.makedirs with exist_ok=True to avoid the error
    os.makedirs(filename_folder, exist_ok=True)

    path = os.path.join(os.getcwd(), 'Ergebnisse', projectname, settings['subname'], settings['filename'])
    settings['savepath'] = os.path.join('Ergebnisse', projectname, settings['subname'], settings['filename'])

    # Save all dictionaries in respective files
    with open(os.path.join(path, 'settings.pkl'), 'wb') as file:
        pickle.dump(settings, file)
    with open(os.path.join(path, 'logs.pkl'), 'wb') as file:
        pickle.dump(logs, file)
    with open(os.path.join(path, 'results.pkl'), 'wb') as file:
        pickle.dump(results, file)
    with open(os.path.join(path, 'data.pkl'), 'wb') as file:
        pickle.dump(data, file)

    return settings