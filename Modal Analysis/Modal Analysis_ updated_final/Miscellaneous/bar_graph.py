import tkinter as tk

def display_dict(dictionary, parent=None, indent=0):
    for key, value in dictionary.items():
        if isinstance(value, dict):
            label = tk.Label(parent, text=f'{key}:')
            label.grid(row=indent, column=0, sticky='w', padx=indent*10)
            display_dict(value, parent, indent+1)
        else:
            label_key = tk.Label(parent, text=f'{key}:')
            label_value = tk.Label(parent, text=f'{value}')
            label_key.grid(row=indent, column=0, sticky='w', padx=indent*10)
            label_value.grid(row=indent, column=1, sticky='w')

# Sample dictionary
my_dict = {'name': 'John', 'age': 25, 'address': {'city': 'New York', 'zip': '10001'}}

# Create a tkinter window
window = tk.Tk()
window.title('Dictionary Viewer')

# Display the dictionary in the tkinter window
display_dict(my_dict, window)

# Start the tkinter event loop
window.mainloop()
