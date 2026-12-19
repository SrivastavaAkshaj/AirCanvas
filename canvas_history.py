
class CanvasHistory:

    def __init__(self, max_history=20):

        self.undo_stack = []
        self.redo_stack = []

        self.max_history = max_history

    def save_state(self, canvas):

        # Save a separate copy of the canvas
        self.undo_stack.append(canvas.copy())

        # Limit memory consumption
        if len(self.undo_stack) > self.max_history:

            self.undo_stack.pop(0)

        # A new action invalidates redo history
        self.redo_stack.clear()

    def undo(self, canvas):

        if not self.undo_stack:

            print("Nothing to undo")
            return canvas

        # Save current state for redo
        self.redo_stack.append(canvas.copy())

        # Restore previous state
        previous_canvas = self.undo_stack.pop()

        print("Undo successful")

        return previous_canvas

    def redo(self, canvas):

        if not self.redo_stack:

            print("Nothing to redo")
            return canvas

        # Save current state for undo
        self.undo_stack.append(canvas.copy())

        if len(self.undo_stack) > self.max_history:

            self.undo_stack.pop(0)

        # Restore next state
        next_canvas = self.redo_stack.pop()

        print("Redo successful")

        return next_canvas

    def undo_count(self):

        return len(self.undo_stack)

    def redo_count(self):

        return len(self.redo_stack)
