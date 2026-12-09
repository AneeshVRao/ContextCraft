import { useState } from "react";

interface Props {
  label: string;
}

export function Counter({ label }: Props) {
  const [n, setN] = useState<number>(0);
  return (
    <button onClick={() => setN(n + 1)}>
      {label}: {n}
    </button>
  );
}

export class Panel {
  render() {
    return <div className="panel">{this.title()}</div>;
  }

  title(): string {
    return "Panel";
  }
}

export function footer(): JSX.Element {
  return <footer>done</footer>;
}
