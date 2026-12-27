/** Twiggy, the night-shift koala, on the branch that grows over the stall. */
export function Twiggy() {
  return (
    <svg className="twiggy" viewBox="0 0 360 230" aria-hidden="true">
      <path d="M360 176c-70-14-160 14-330 2 90 26 230 14 330 26z" fill="#5b3524" stroke="#1b1030" strokeWidth="5" strokeLinejoin="round" />
      <g fill="#1f8a5b" stroke="#1b1030" strokeWidth="4" strokeLinejoin="round">
        <path d="M40 178C18 150 8 160 2 184c14 10 28 8 38-6zM66 182c-22 14-24 28-12 42 16-8 20-24 12-42zM312 168c-8-30 4-40 28-42 2 22-8 36-28 42zM284 186c-4 26 6 36 28 36-2-20-12-32-28-36z" />
      </g>
      <g className="twiggy-body" stroke="#1b1030" strokeWidth="5" strokeLinejoin="round" strokeLinecap="round">
        <path d="M118 188c-12-62 14-98 56-98s68 36 56 98z" fill="#a9afcb" />
        <path d="M146 188c-8-36 6-60 28-60s36 24 28 60z" fill="#eef0fa" stroke="none" />
        <circle cx="106" cy="58" r="33" fill="#a9afcb" />
        <circle cx="242" cy="58" r="33" fill="#a9afcb" />
        <circle cx="106" cy="60" r="17" fill="#f3b6cd" stroke="none" />
        <circle cx="242" cy="60" r="17" fill="#f3b6cd" stroke="none" />
        <path d="M174 28c44 0 66 24 66 56s-28 50-66 50-66-18-66-50 22-56 66-56z" fill="#a9afcb" />
        <ellipse cx="174" cy="88" rx="14" ry="21" fill="#1b1030" stroke="none" />
        <path d="M164 118c6 5 14 5 20 0" fill="none" strokeWidth="4" />
        <circle cx="130" cy="104" r="8" fill="#f3b6cd" stroke="none" />
        <circle cx="218" cy="104" r="8" fill="#f3b6cd" stroke="none" />
        <g className="eyes-open" stroke="none">
          <circle cx="142" cy="80" r="9" fill="#1b1030" />
          <circle cx="206" cy="80" r="9" fill="#1b1030" />
          <circle cx="145" cy="77" r="3" fill="#fff" />
          <circle cx="209" cy="77" r="3" fill="#fff" />
        </g>
        <path className="eyes-closed" d="M132 80c5 7 15 7 20 0M196 80c5 7 15 7 20 0" fill="none" />
        <path d="M118 138c26 18 86 18 112 0l4 16c-32 18-88 18-120 0z" fill="#e4156b" />
        <path d="M112 190c-6-22 32-26 34 0zM202 190c2-26 40-22 34 0z" fill="#a9afcb" />
      </g>
    </svg>
  );
}
